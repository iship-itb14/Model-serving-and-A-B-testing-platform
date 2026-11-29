-- ModelGate schema v1

CREATE TABLE models (
    id              BIGSERIAL PRIMARY KEY,
    name            TEXT        NOT NULL,
    version         TEXT        NOT NULL,
    format          TEXT        NOT NULL CHECK (format IN ('sklearn', 'xgboost', 'onnx')),
    storage_uri     TEXT        NOT NULL,          -- directory holding model file + metadata.json
    status          TEXT        NOT NULL CHECK (status IN ('registered', 'deploying', 'live', 'failed', 'stopped')),
    status_detail   TEXT,
    feature_names   JSONB       NOT NULL,          -- ordered list of input feature names
    label_column    TEXT,
    endpoint        TEXT,                          -- internal URL once live
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    deploy_requested_at TIMESTAMPTZ,
    live_at         TIMESTAMPTZ,
    UNIQUE (name, version)
);

-- Per-feature training distribution, computed once at upload time.
CREATE TABLE training_baselines (
    model_name  TEXT    NOT NULL,
    version     TEXT    NOT NULL,
    feature     TEXT    NOT NULL,
    kind        TEXT    NOT NULL CHECK (kind IN ('numeric', 'categorical')),
    n           INTEGER NOT NULL CHECK (n > 0),
    baseline    JSONB   NOT NULL,
    PRIMARY KEY (model_name, version, feature),
    FOREIGN KEY (model_name, version) REFERENCES models (name, version) ON DELETE CASCADE
);

-- One row per served prediction. request_id is the idempotency key: Pub/Sub is at-least-once,
-- so the consumer inserts with ON CONFLICT DO NOTHING and duplicates are absorbed here.
CREATE TABLE predictions (
    request_id          UUID        PRIMARY KEY,
    model_name          TEXT        NOT NULL,
    version             TEXT        NOT NULL,
    features            JSONB       NOT NULL,
    prediction          TEXT        NOT NULL,
    probabilities       JSONB,
    latency_ms          REAL        NOT NULL,
    upstream_latency_ms REAL        NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL,      -- when the router served it
    inserted_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    schema_version      SMALLINT    NOT NULL
);
CREATE INDEX predictions_model_time ON predictions (model_name, created_at);
CREATE INDEX predictions_model_version_time ON predictions (model_name, version, created_at);

-- True labels. No foreign key to predictions on purpose: feedback and prediction messages travel
-- independently, so a label may legitimately arrive before its prediction row is inserted.
CREATE TABLE feedback (
    request_id  UUID        PRIMARY KEY,
    label       TEXT        NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL,
    inserted_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE drift_reports (
    id           BIGSERIAL PRIMARY KEY,
    run_id       UUID        NOT NULL,
    run_at       TIMESTAMPTZ NOT NULL,
    model_name   TEXT        NOT NULL,
    version      TEXT        NOT NULL,
    feature      TEXT        NOT NULL,
    kind         TEXT        NOT NULL,
    test         TEXT        NOT NULL CHECK (test IN ('ks', 'chi2')),
    statistic    DOUBLE PRECISION NOT NULL,
    p_value      DOUBLE PRECISION NOT NULL,
    psi          DOUBLE PRECISION NOT NULL,
    drifted      BOOLEAN     NOT NULL,
    n_recent     INTEGER     NOT NULL,
    n_baseline   INTEGER     NOT NULL,
    window_start TIMESTAMPTZ NOT NULL,
    window_end   TIMESTAMPTZ NOT NULL
);
CREATE INDEX drift_reports_model_time ON drift_reports (model_name, run_at);

CREATE TABLE ab_results (
    id            BIGSERIAL PRIMARY KEY,
    run_id        UUID        NOT NULL,
    run_at        TIMESTAMPTZ NOT NULL,
    model_name    TEXT        NOT NULL,
    version_a     TEXT        NOT NULL,
    version_b     TEXT        NOT NULL,
    n_a           INTEGER     NOT NULL,
    correct_a     INTEGER     NOT NULL,
    n_b           INTEGER     NOT NULL,
    correct_b     INTEGER     NOT NULL,
    accuracy_a    DOUBLE PRECISION,
    accuracy_b    DOUBLE PRECISION,
    ci_low_a      DOUBLE PRECISION,
    ci_high_a     DOUBLE PRECISION,
    ci_low_b      DOUBLE PRECISION,
    ci_high_b     DOUBLE PRECISION,
    z_stat        DOUBLE PRECISION,
    p_value       DOUBLE PRECISION,
    alpha         DOUBLE PRECISION NOT NULL,
    significant   BOOLEAN     NOT NULL,
    winner        TEXT,                        -- NULL unless significant
    verdict       TEXT        NOT NULL,
    action        TEXT                         -- e.g. 'rollback' if auto-rollback fired
);
CREATE INDEX ab_results_model_time ON ab_results (model_name, run_at);

-- Audit trail of traffic-split changes (who/when/what), written by the management API.
CREATE TABLE split_changes (
    id          BIGSERIAL PRIMARY KEY,
    model_name  TEXT        NOT NULL,
    weights     JSONB       NOT NULL,
    source      TEXT        NOT NULL,
    changed_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
