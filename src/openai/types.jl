using JSON
using OrderedCollections
using Base64

using FlootyAbstract: AbstractProviderObject, AbstractAttachment, AbstractLLMProvider, AbstractMessage, AbstractTool, AbstractToolCall, AbstractModel, model_name, model_provider, AbstractChatResponse, response_message, OpenAICompatibleProvider

# OpenAI Provider implementation
# OpenAI is the canonical OpenAI-compatible provider

mutable struct OpenAIProvider <: OpenAICompatibleProvider
    baseURL::String
    apiKey::String
    timeout::Int64

    function OpenAIProvider(; baseURL::String="https://api.openai.com/v1", apiKey::String="", timeout::Int64=120)
        new(rstrip(baseURL, '/'), apiKey, timeout)
    end
end


"""
    LlamaCppProvider

OpenAI-compatible provider for FlootyHub / llama.cpp models (`llamacpp:` picker
names). It speaks `/v1/chat/completions` — never the Ollama `/api/chat` surface.
The base URL is resolved from `LLAMACPP_BASE_URL` (set by FlootyHub/the node)
unless one is supplied explicitly.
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

mutable struct OpenRouterProvider <: OpenAICompatibleProvider
    baseURL::String
    apiKey::String
    timeout::Int64
    siteUrl::String
    siteName::String

    function OpenRouterProvider(; baseURL::String="https://openrouter.ai/api/v1",
                                apiKey::String="", timeout::Int64=120,
                                siteUrl::String="", siteName::String="")
        new(rstrip(baseURL, '/'), apiKey, timeout, siteUrl, siteName)
    end
end


# Base types for the type system
abstract type OpenAIObject <: AbstractProviderObject end
abstract type OpenAIRequest <: OpenAIObject end
abstract type OpenAIResponse <: AbstractChatResponse end

struct OpenAIError <: AbstractFlootyError
    message::String
    status::Int
    type::String
end


Base.show(io::IO, e::OpenAIError) = print(io, "OpenAIError($(e.status)): $(e.type) - $(e.message)")

mutable struct OpenAIFunction <: AbstractProviderObject
    name::String
    description::Union{String,Nothing}
    parameters::Union{OrderedDict{String,Any},Nothing}
    arguments::Union{String,Nothing}
end

function OpenAIFunction(name::String, desc::Union{String,Nothing},
                        params::Union{AbstractDict,Nothing})
    converted = params === nothing ? nothing :
                OrderedDict{String,Any}(String(k) => v for (k, v) in params)
    return OpenAIFunction(name, desc, converted, nothing)
end

function StructUtils.lower(x::OpenAIFunction)
    if x.arguments !== nothing
        return OrderedDict{String,Any}(
            "name" => x.name,
            "arguments" => x.arguments,
        )
    else
        return OrderedDict{String,Any}(
            "name" => x.name,
            "description" => x.description,
            "parameters" => x.parameters,
        )
    end
end

function StructUtils.lift(::Type{OpenAIFunction}, x::AbstractDict)
    name = String(get(x, "name", ""))
    if haskey(x, "arguments")
        args_str = get(x, "arguments", nothing)
        args_dict = args_str isa AbstractString ?
            try JSON.parse(args_str; dicttype = OrderedDict{String,Any}) catch _ OrderedDict{String,Any}() end :
            OrderedDict{String,Any}(String(k) => v for (k, v) in pairs(args_str))
        return OpenAIFunction(name, nothing, args_dict, String(args_str))
    else
        desc = get(x, "description", nothing)
        params = get(x, "parameters", nothing)
        if params isa AbstractDict
            params = OrderedDict{String,Any}(String(k) => v for (k, v) in pairs(params))
        end
        return OpenAIFunction(name, desc, params, nothing)
    end
end

function _lift_openai_function(x::AbstractDict)
    name = String(get(x, "name", ""))
    if haskey(x, "arguments")
        args_str = get(x, "arguments", nothing)
        args_dict = args_str isa AbstractString ?
            try JSON.parse(args_str; dicttype = OrderedDict{String,Any}) catch _ OrderedDict{String,Any}() end :
            OrderedDict{String,Any}(String(k) => v for (k, v) in pairs(args_str))
        return OpenAIFunction(name, nothing, args_dict, String(args_str))
    else
        desc = get(x, "description", nothing)
        params = get(x, "parameters", nothing)
        if params isa AbstractDict
            params = OrderedDict{String,Any}(String(k) => v for (k, v) in pairs(params))
        end
        return OpenAIFunction(name, desc, params, nothing)
    end
end

StructUtils.@tags struct OpenAITool <: AbstractTool
    type::String
    function_::OpenAIFunction &(json=(name="function",),)
end

StructUtils.lower(x::OpenAITool) = Dict{String,Any}(
    "type" => x.type,
    "function" => x.function_,
)

function StructUtils.lift(::Type{OpenAITool}, x::AbstractDict)
    f = get(x, "function", get(x, "function_", nothing))
    f = f isa AbstractDict ? f : Dict{String,Any}()
    return OpenAITool(String(get(x, "type", "function")), _lift_openai_function(f))
end

FlootyAbstract.tool_name(tool::OpenAITool) = tool.function_.name
FlootyAbstract.tool_description(tool::OpenAITool) = tool.function_.description
FlootyAbstract.tool_parameters(tool::OpenAITool) = tool.function_.parameters

StructUtils.@tags struct OpenAIToolCall <: AbstractToolCall
    id::String
    type::String
    function_::OpenAIFunction &(json=(name="function",),)
end

StructUtils.lower(call::OpenAIToolCall) = Dict{String,Any}(
    "id" => call.id,
    "type" => call.type,
    "function" => call.function_,
)

function StructUtils.lift(::Type{OpenAIToolCall}, x::AbstractDict)
    f = get(x, "function", get(x, "function_", nothing))
    f = f isa AbstractDict ? f : Dict{String,Any}()
    return OpenAIToolCall(String(get(x, "id", "")),
                          String(get(x, "type", "function")),
                          _lift_openai_function(f))
end

FlootyAbstract.call_name(call::OpenAIToolCall) = call.function_.name
FlootyAbstract.call_arguments(call::OpenAIToolCall) = begin
    if call.function_.arguments !== nothing
        try
            JSON.parse(call.function_.arguments; dicttype = Dict{String,Any})
        catch
            Dict{String,Any}()
        end
    else
        Dict{String,Any}()
    end
end
FlootyAbstract.call_id(call::OpenAIToolCall) = call.id

# Image content for vision models
struct OpenAIImageUrl <: AbstractProviderObject
    url::String
    detail::String

    function OpenAIImageUrl(url::String; detail::String="auto")
        new(url, detail)
    end
end


struct OpenAIImageContent <: AbstractProviderObject
    type::String
    image_url::OpenAIImageUrl

    function OpenAIImageContent(url::String; detail::String="auto")
        new("image_url", OpenAIImageUrl(url; detail=detail))
    end
end


# Text content for multimodal messages
struct OpenAITextContent <: AbstractProviderObject
    type::String
    text::String

    function OpenAITextContent(text::String)
        new("text", text)
    end
end


# Message content can be String or Vector of content items
const OpenAIMessageContent = Union{String, Vector{<:AbstractProviderObject}}

StructUtils.@kwdef struct OpenAIMessage <: AbstractMessage
    role::String = "user"
    content::Union{String, Vector{<:AbstractProviderObject}, Nothing} = nothing
    tool_calls::Union{Vector{OpenAIToolCall}, Nothing} = nothing
    tool_call_id::Union{String, Nothing} = nothing
    name::Union{String, Nothing} = nothing
    _type::String = "OpenAIMessage"
end

StructUtils.fielddefaults(::StructUtils.StructStyle, ::Type{OpenAIMessage}) = (
    role = "user", content = nothing, tool_calls = nothing,
    tool_call_id = nothing, name = nothing, _type = "OpenAIMessage",
)


# Custom serialization for OpenAI API format
function StructUtils.lower(msg::OpenAIMessage)
    d = Dict{String,Any}(
        "role" => msg.role,
        "_type" => "OpenAIMessage"  # Include type discriminator
    )
    if msg.content !== nothing
        d["content"] = msg.content
    end
    if msg.tool_calls !== nothing && !isempty(msg.tool_calls)
        d["tool_calls"] = msg.tool_calls
    end
    if msg.tool_call_id !== nothing
        d["tool_call_id"] = msg.tool_call_id
    end
    if msg.name !== nothing
        d["name"] = msg.name
    end
    return d
end

# Request Types
@kwdef struct ChatCompletionRequest <: OpenAIRequest
    model::String = "gpt-4"
    messages::Vector{OpenAIMessage} = []
    temperature::Union{Float64, Nothing} = nothing
    top_p::Union{Float64, Nothing} = nothing
    n::Union{Int, Nothing} = nothing
    stream::Bool = false
    stop::Union{String, Vector{String}, Nothing} = nothing
    max_tokens::Union{Int, Nothing} = nothing
    presence_penalty::Union{Float64, Nothing} = nothing
    frequency_penalty::Union{Float64, Nothing} = nothing
    tools::Union{Vector{OpenAITool}, Nothing} = nothing
    tool_choice::Union{String, Nothing} = nothing
    response_format::Union{Dict{String,Any}, Nothing} = nothing
end


# Delta content for streaming. `reasoning_content`/`reasoning`/`thinking` carry
# a reasoning model's deltas (qwen/DeepSeek/OpenRouter shapes).
struct DeltaContent <: OpenAIObject
    role::Union{String, Nothing}
    content::Union{String, Nothing}
    reasoning_content::Union{String, Nothing}
    reasoning::Union{String, Nothing}
    thinking::Union{String, Nothing}
    tool_calls::Union{Vector{OpenAIToolCall}, Nothing}
end

StructUtils.fielddefaults(::StructUtils.StructStyle, ::Type{DeltaContent}) = (
    role = nothing, content = nothing, reasoning_content = nothing,
    reasoning = nothing, thinking = nothing, tool_calls = nothing,
)


@kwdef struct ChatCompletionChoice <: OpenAIResponse
    index::Int = 0
    message::Union{OpenAIMessage, Nothing} = nothing
    delta::Union{DeltaContent, Nothing} = nothing
    finish_reason::Union{String, Nothing} = nothing
    logprobs::Union{Nothing, Any} = nothing
end

StructUtils.fielddefaults(::StructUtils.StructStyle, ::Type{ChatCompletionChoice}) = (
    index = 0, message = nothing, delta = nothing,
    finish_reason = nothing, logprobs = nothing,
)


# Token details
struct TokenDetails <: OpenAIObject
    cached_tokens::Int
end

StructUtils.fielddefaults(::StructUtils.StructStyle, ::Type{TokenDetails}) = (
    cached_tokens = 0,
)


# Completion token details
struct CompletionTokenDetails <: OpenAIObject
    reasoning_tokens::Int
end

StructUtils.fielddefaults(::StructUtils.StructStyle, ::Type{CompletionTokenDetails}) = (
    reasoning_tokens = 0,
)


# Usage statistics
struct CompletionUsage <: OpenAIObject
    prompt_tokens::Int
    completion_tokens::Int
    total_tokens::Int
    prompt_tokens_details::Union{TokenDetails, Nothing}
    completion_tokens_details::Union{CompletionTokenDetails, Nothing}
end

StructUtils.fielddefaults(::StructUtils.StructStyle, ::Type{CompletionUsage}) = (
    prompt_tokens = 0, completion_tokens = 0, total_tokens = 0,
    prompt_tokens_details = nothing, completion_tokens_details = nothing,
)


@kwdef struct ChatCompletionResponse <: OpenAIResponse
    id::String
    object::String
    created::Int
    model::String
    choices::Vector{ChatCompletionChoice}
    usage::Union{CompletionUsage, Nothing} = nothing
    service_tier::Union{String, Nothing} = nothing
    system_fingerprint::Union{String, Nothing} = nothing
end

StructUtils.fielddefaults(::StructUtils.StructStyle, ::Type{ChatCompletionResponse}) = (
    id = "", object = "chat.completion", created = 0, model = "",
    choices = ChatCompletionChoice[], usage = nothing,
    service_tier = nothing, system_fingerprint = nothing,
)


function FlootyAbstract.response_message(response::ChatCompletionResponse)
    isempty(response.choices) && error("ChatCompletionResponse has no choices")
    response.choices[1].message
end

@kwdef struct ChatCompletionChunk <: OpenAIResponse
    id::String
    object::String
    created::Int
    model::String
    choices::Vector{ChatCompletionChoice}
end

StructUtils.fielddefaults(::StructUtils.StructStyle, ::Type{ChatCompletionChunk}) = (
    id = "", object = "chat.completion.chunk", created = 0, model = "",
    choices = ChatCompletionChoice[],
)


# Embedding request/response
@kwdef struct EmbeddingRequest <: OpenAIRequest
    model::String = "text-embedding-3-small"
    input::Union{String, Vector{String}} = ""
    encoding_format::Union{String, Nothing} = nothing
    dimensions::Union{Int, Nothing} = nothing
end


struct EmbeddingData <: OpenAIResponse
    object::String
    embedding::Vector{Float64}
    index::Int
end


@kwdef struct EmbeddingResponse <: OpenAIResponse
    object::String
    data::Vector{EmbeddingData}
    model::String
    usage::Union{Dict{String,Int}, Nothing} = nothing
end


# Models
struct OpenAIModel <: AbstractModel
    id::String
    object::String
    created::Int
    owned_by::String
end


FlootyAbstract.model_name(model::OpenAIModel) = model.id
FlootyAbstract.model_provider(model::OpenAIModel) = :openai

function Base.show(io::IO, model::OpenAIModel)
    print(io, "OpenAIModel(", model.id, ")")
    print(io, " owned_by=", model.owned_by)
end

# Embedder implementation for ContextManager
using FlootyAbstract: AbstractEmbedder

struct OpenAIEmbedder <: AbstractEmbedder
    provider::OpenAIProvider
    model::String
end

function FlootyAbstract.embed(embedder::OpenAIEmbedder, text::String)
    response = embed(embedder.provider, text, embedder.model)
    return response.data[1].embedding
end

function FlootyAbstract.embed(embedder::OpenAIEmbedder, texts::Vector{String})
    response = embed(embedder.provider, texts, embedder.model)
    return [d.embedding for d in response.data]
end
