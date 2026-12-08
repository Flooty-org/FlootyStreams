# llamacpp/types.jl — llama.cpp / FlootyHub provider.
#
# llama.cpp's native surface (/completion, /props, /slots, /health) and Ollama's
# (/api/chat, /api/tags, /api/pull) are DIFFERENT. FlootyHub exposes an
# OpenAI-compatible surface (/v1/chat/completions), so this provider speaks that
# — it is NOT the Ollama /api/chat NDJSON client.

# Base URL registry. FlootyHub/the node sets this when it serves; Flooty reads it
# via create_provider_instance(:llamacpp) without importing FlootyHub.
const LLAMACPP_BASE_URL = Ref{String}("http://127.0.0.1:11434")

function set_llamacpp_base_url!(url::AbstractString)
    s = String(url)
    endswith(s, "/") && (s = chop(s))
    endswith(s, "/v1") && (s = s[1:end-3])
    LLAMACPP_BASE_URL[] = s
    return s
end

"""
    LlamaCppProvider

OpenAI-compatible provider for FlootyHub / llama.cpp models (`llamacpp:` picker
names). It speaks `/v1/chat/completions` — never the Ollama `/api/chat` surface.
The base URL is resolved from `LLAMACPP_BASE_URL` unless supplied explicitly.
"""
mutable struct LlamaCppProvider <: OpenAICompatibleProvider
    baseURL::String
    apiKey::String
    timeout::Int64

    function LlamaCppProvider(; baseURL::String = "", apiKey::String = "",
                              timeout::Int64 = 120)
        base = isempty(strip(baseURL)) ? String(LLAMACPP_BASE_URL[]) : String(baseURL)
        new(rstrip(base, '/'), apiKey, timeout)
    end
end
