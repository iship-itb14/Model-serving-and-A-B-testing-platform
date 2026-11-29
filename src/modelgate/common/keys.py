"""Redis key layout (shared contract between the management API and the router).

* ``split:{model}``              hash   version -> integer weight (percent, sums to 100)
* ``endpoint:{model}:{version}`` string internal base URL of that version's serving Service
* ``seq:{model}``                int    request counter for block randomization (router only)

``ROUTE_LUA`` is the router's whole Redis interaction per request, in ONE round trip: read the split,
bump the counter (only if the model exists, so junk model names create no keys), and return every
version's endpoint. It builds ``endpoint:*`` key names inside the script, which is fine on a
standalone Redis such as Memorystore Basic/Standard (it would not be valid on Redis Cluster).
"""


def split_key(model: str) -> str:
    return f"split:{model}"


def endpoint_key(model: str, version: str) -> str:
    return f"endpoint:{model}:{version}"


def seq_key(model: str) -> str:
    return f"seq:{model}"


# KEYS[1] = split key, KEYS[2] = seq key; ARGV[1] = endpoint key prefix "endpoint:{model}:",
# ARGV[2] = "1" to increment the sequence counter.
# Returns {} if the model has no split, else {flat_split, seq, endpoints_in_split_order}.
ROUTE_LUA = """
local split = redis.call('HGETALL', KEYS[1])
if #split == 0 then return {} end
local seq = 0
if ARGV[2] == '1' then seq = redis.call('INCR', KEYS[2]) end
local eps = {}
for i = 1, #split, 2 do
  local ep = redis.call('GET', ARGV[1] .. split[i])
  if ep then eps[#eps + 1] = ep else eps[#eps + 1] = '' end
end
return {split, seq, eps}
"""
