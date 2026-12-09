module FlootyStreams

using FlootyAbstract
using FlootyBase
using StructUtils

# Provider lifecycle hooks (implemented per-provider). Providers with no
# process to start (HTTP-only providers) are trivially "started".
function start_provider end
function stop_provider end
start_provider(::FlootyAbstract.AbstractLLMProvider) = true
stop_provider(::FlootyAbstract.AbstractLLMProvider) = true

# Declared up front so per-provider `function FlootyStreams.<fn>(...)` methods
# can be defined in any include order (flootycompute before router).
function systemone_raw end
function systemone end
function peer_model_roles end
function announce_models! end

# Model cache utility (for all providers)
include("model_cache.jl")

# Ollama
include("ollama/types.jl")
include("ollama/tools.jl")
include("ollama/websearch.jl")
include("ollama/chat.jl")
include("ollama/decision.jl")
include("ollama/speech.jl")
include("ollama/utils.jl")
include("ollama/interface.jl")

# OpenAI
include("openai/types.jl")
include("openai/tools.jl")
# llama.cpp / FlootyHub (OpenAI-compatible provider; own folder, not Ollama).
include("llamacpp/types.jl")
include("llamacpp/interface.jl")
include("llamacpp/native.jl")
include("openai/chat.jl")
include("openai/utils.jl")
include("openai/interface.jl")

# Chutes (OpenAI-compatible)
include("openai/chutes.jl")

# OpenRouter (OpenAI-compatible)
include("openai/openrouter.jl")

# FlootyCompute P2P (Rust/iroh via libflootycompute)
include("flootycompute/types.jl")
include("flootycompute/interface.jl")

# Provider router (local Hub + remote Compute)
include("router/types.jl")
include("router/interface.jl")

export create_stream
export OllamaMessage, OllamaError, OllamaTool, OllamaToolCall, ImageAttachment, ImageData, OllamaProvider, LlamaCppProvider, LLAMACPP_BASE_URL, set_llamacpp_base_url!
export LlamaCppNative, llamacpp_health, llamacpp_props, llamacpp_slots, llamacpp_metrics, llamacpp_tokenize, llamacpp_slot_report
export OllamaModel
export OllamaSpeechResponse
export SystemOneRequest, SystemOneResponse, SystemOneUsage
export SystemOneQuestion, SystemOneChoiceQuestion, SystemOneNoulQuestion, SystemOneScoreQuestion
export SystemOneAnswer, SystemOneChoiceAnswer, SystemOneNoulAnswer, SystemOneScoreAnswer
export systemone, has_capability, is_decision_model, model_capabilities
export WebSearchResult, WebSearchResponse, WebFetchResponse, OllamaWebSearchProvider
export OpenAIMessage, OpenAIError, OpenAITool, OpenAIToolCall, OpenAIProvider
export OpenAIModel
export OpenAIFunction, OpenAITextContent, OpenAIImageContent, OpenAIImageUrl
export parse_tool_block
export ChutesProvider, OpenRouterProvider
export FlootyComputeProvider, FlootyComputeModel, GLOBAL_FLOOTYCOMPUTE_PROVIDER, add_peer
export RouterProvider, RouterModel
export start_provider, stop_provider
export get_cached_models, cache_models, invalidate_model_cache, clear_model_cache, DEFAULT_CACHE_TTL
export GLOBAL_PROVIDER
export AbstractFlootyError, ToolError

function __init__()
    FlootyBase.register_message_subtype!(:OllamaMessage, OllamaMessage)
    FlootyBase.register_message_subtype!(:OpenAIMessage, OpenAIMessage)
    FlootyBase.register_model_subtype!(:OllamaModel, OllamaModel)
    FlootyBase.register_model_subtype!(:OpenAIModel, OpenAIModel)
    FlootyBase.register_model_subtype!(:FlootyComputeModel, FlootyComputeModel)
    url = strip(get(ENV, "FLOOTYHUB_URL", ""))
    isempty(url) || set_llamacpp_base_url!(url)
end


end # module FlootyStreams
