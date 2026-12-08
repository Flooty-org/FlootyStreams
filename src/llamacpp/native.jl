# llamacpp/native.jl — llama.cpp `llama-server` NATIVE HTTP API client.
#
# llama-server exposes its own engine surface (`/health`, `/props`, `/slots`,
# `/metrics`, `/tokenize`) in addition to the OpenAI-compatible `/v1/*` one.
# This is DIFFERENT from Ollama's `/api/*`. We keep it here (never in the Ollama
# client) so a real llama-server backend can be inspected for slot/context
# telemetry while generation still rides the OpenAI surface.
#
# Every call degrades gracefully: a missing endpoint (e.g. FlootyHub, which is
# not llama-server) returns `nothing`/`false` instead of throwing.

using HTTP
using JSON

"""
    LlamaCppNative(; baseURL = LLAMACPP_BASE_URL[], timeout = 5)

Client for a llama.cpp `llama-server`'s native endpoints. `baseURL` is the
server root (e.g. `http://127.0.0.1:8080`), not a `/v1` base.
"""
struct LlamaCppNative
    baseURL::String
    timeout::Int

    function LlamaCppNative(; baseURL::AbstractString = String(LLAMACPP_BASE_URL[]),
                            timeout::Integer = 5)
        new(rstrip(String(baseURL), '/'), Int(timeout))
    end
end

function _llamacpp_request(method::AbstractString, base::AbstractString,
                           path::AbstractString, timeout::Integer; body = nothing)
    url = rstrip(String(base), '/') * String(path)
    try
        resp = if body === nothing
            HTTP.request(method, url; readtimeout = timeout * 1000, retry = false)
        else
            HTTP.request(method, url, ["Content-Type" => "application/json"],
                         JSON.json(body; omit_null = true);
                         readtimeout = timeout * 1000, retry = false)
        end
        return resp.status == 200 ? resp.body : nothing
    catch
        return nothing
    end
end

_llamacpp_json(base, path, timeout; body = nothing) = begin
    raw = _llamacpp_request(body === nothing ? "GET" : "POST", base, path, timeout; body = body)
    raw === nothing && return nothing
    try
        JSON.parse(String(raw); dicttype = Dict{String,Any})
    catch
        nothing
    end
end

"True when `/health` answers 200 (`{\"status\":\"ok\"}` on llama-server)."
llamacpp_health(n::LlamaCppNative = LlamaCppNative())::Bool =
    _llamacpp_request("GET", n.baseURL, "/health", n.timeout) !== nothing

"Server properties (`/props`): model path, `n_ctx`, total slots, build info…"
llamacpp_props(n::LlamaCppNative = LlamaCppNative()) =
    _llamacpp_json(n.baseURL, "/props", n.timeout)

"Per-slot state (`/slots`): ids, `is_processing`, per-slot context, prompts."
function llamacpp_slots(n::LlamaCppNative = LlamaCppNative())
    raw = _llamacpp_request("GET", n.baseURL, "/slots", n.timeout)
    raw === nothing && return nothing
    return try
        JSON.parse(String(raw); dicttype = Dict{String,Any})
    catch
        nothing
    end
end

"Prometheus metrics text (`/metrics`), or `nothing`."
function llamacpp_metrics(n::LlamaCppNative = LlamaCppNative())
    raw = _llamacpp_request("GET", n.baseURL, "/metrics", n.timeout)
    return raw === nothing ? nothing : String(raw)
end

"Tokenize `text` via `/tokenize`; returns the parsed JSON reply or `nothing`."
llamacpp_tokenize(n::LlamaCppNative = LlamaCppNative(), text::AbstractString = "") =
    _llamacpp_json(n.baseURL, "/tokenize", n.timeout; body = Dict("content" => String(text)))

# Convenience: the same calls through a LlamaCppProvider (uses its baseURL).
llamacpp_health(p::LlamaCppProvider)::Bool = llamacpp_health(LlamaCppNative(baseURL = p.baseURL))
llamacpp_props(p::LlamaCppProvider) = llamacpp_props(LlamaCppNative(baseURL = p.baseURL))
llamacpp_slots(p::LlamaCppProvider) = llamacpp_slots(LlamaCppNative(baseURL = p.baseURL))
llamacpp_metrics(p::LlamaCppProvider) = llamacpp_metrics(LlamaCppNative(baseURL = p.baseURL))
llamacpp_tokenize(p::LlamaCppProvider, text::AbstractString) =
    llamacpp_tokenize(LlamaCppNative(baseURL = p.baseURL), text)

# ─── Unified slot report (native llama-server OR FlootyHub) ───────────────────

function _hub_model_slots(base::AbstractString; timeout::Integer = 5)
    url = rstrip(String(base), '/') * "/api/model/slots"
    try
        r = HTTP.get(url; readtimeout = timeout * 1000, retry = false)
        return r.status == 200 ? JSON.parse(String(r.body); dicttype = Dict{String,Any}) : nothing
    catch
        return nothing
    end
end

"""
    llamacpp_slot_report(baseURL = LLAMACPP_BASE_URL[]; timeout = 3)

Unified engine report that combines the best of both surfaces:
  * a real `llama-server` → native `/props` + `/slots` + `/health`;
  * otherwise (e.g. FlootyHub) → its `/api/model/slots`.
Never throws; returns a dict describing which backend answered.
"""
function llamacpp_slot_report(baseURL::AbstractString = String(LLAMACPP_BASE_URL[]);
                              timeout::Integer = 3)
    n = LlamaCppNative(baseURL = baseURL, timeout = timeout)
    props = llamacpp_props(n)
    slots = llamacpp_slots(n)
    if props === nothing && slots === nothing
        hub = _hub_model_slots(String(baseURL); timeout = timeout)
        return Dict{String,Any}("backend" => "hub", "available" => hub !== nothing,
                                "data" => hub)
    end
    return Dict{String,Any}("backend" => "llama-server", "available" => true,
                            "health" => llamacpp_health(n),
                            "props" => props, "slots" => slots)
end
