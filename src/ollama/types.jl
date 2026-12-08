using JSON
using OrderedCollections
using Base64

using FlootyAbstract: AbstractProviderObject, AbstractAttachment, AbstractLLMProvider, AbstractMessage, AbstractTool, AbstractModel, model_name, model_provider, AbstractChatResponse, response_message

# absract/provider.jl - OllamaProvider implementation

mutable struct OllamaProvider <: AbstractLLMProvider
    baseURL::String
    timeout::Int64
    api_key::Union{String,Nothing}

    function OllamaProvider(; baseURL::String="http://127.0.0.1:11434", timeout::Int64=120,
                            apiKey::Union{AbstractString,Nothing}=nothing)
        key = apiKey === nothing ? nothing : String(strip(apiKey))
        new(rstrip(baseURL, '/'), timeout, (key === nothing || isempty(key)) ? nothing : key)
    end
end


# Core type definitions for OllamaJL

# Base types for the type system
abstract type OllamaObject <: AbstractProviderObject end
abstract type OllamaRequest <: OllamaObject end
abstract type OllamaResponse <: AbstractChatResponse end

struct OllamaError <: AbstractFlootyError
    message::String
    status::Int
end


Base.show(io::IO, e::OllamaError) = print(io, "OllamaError($(e.status)): $(e.message)")

struct OllamaFunction <: AbstractProviderObject
    name::String
    description::String
    parameters::Vector{ToolParameter}
end

function _lift_ollama_function(x)
    x isa OllamaFunction && return x
    d = x isa AbstractDict ? x : Dict{String,Any}()
    params = get(d, "parameters", nothing)
    pts = ToolParameter[]
    if params isa AbstractDict
        props = get(params, "properties", Dict{String,Any}())
        req = get(params, "required", String[])
        for (n, info) in pairs(props)
            info_d = info isa AbstractDict ? info : Dict{String,Any}()
            push!(pts, ToolParameter(
                String(n),
                String(get(info_d, "type", "string")),
                String(get(info_d, "description", ""));
                required = String(n) in req,
            ))
        end
    elseif params isa AbstractVector
        append!(pts, params)
    end
    OllamaFunction(String(get(d, "name", "")), String(get(d, "description", "")), pts)
end

StructUtils.@tags struct OllamaTool <: AbstractTool
    type::String
    function_::OllamaFunction &(json=(name="function",),)
end


FlootyAbstract.tool_name(tool::OllamaTool) = tool.function_.name
FlootyAbstract.tool_description(tool::OllamaTool) = tool.function_.description
FlootyAbstract.tool_parameters(tool::OllamaTool) = tool.function_.parameters

struct OllamaToolCallFunction <: AbstractProviderObject
    name::String
    arguments::Dict{String,Any}
end


StructUtils.@tags struct OllamaToolCall <: AbstractToolCall
    function_::OllamaToolCallFunction &(json=(name="function",),)
    id::Union{String,Nothing}
end

StructUtils.lower(x::OllamaTool) = Dict{String,Any}(
    "type" => x.type,
    "function" => x.function_,
)

function StructUtils.lift(::Type{OllamaTool}, x::AbstractDict)
    f = get(x, "function", get(x, "function_", nothing))
    return OllamaTool(String(get(x, "type", "function")), _lift_ollama_function(f))
end

StructUtils.lower(x::OllamaToolCall) = Dict{String,Any}(
    "function" => Dict{String,Any}(
        "name" => x.function_.name,
        "arguments" => x.function_.arguments,
    ),
    "id" => x.id,
)

function StructUtils.lift(::Type{OllamaToolCall}, x::AbstractDict)
    f = get(x, "function", get(x, "function_", nothing))
    f = f isa AbstractDict ? f : Dict{String,Any}()
    name = String(get(f, "name", "unknown"))
    args = get(f, "arguments", Dict{String,Any}())
    if args isa AbstractString
        args = try JSON.parse(args; dicttype = Dict{String,Any}) catch _ Dict{String,Any}() end
    end
    args_dict = args isa AbstractDict ?
        Dict{String,Any}(String(k) => v for (k, v) in pairs(args)) : Dict{String,Any}()
    id = get(x, "id", nothing)
    return OllamaToolCall(OllamaToolCallFunction(name, args_dict),
                          id === nothing ? nothing : String(id))
end
    
    # Constructor from Dict (e.g., from JSON.parse)
    function OllamaToolCall(data::Dict)
        func_data = get(data, "function", data)
        name = get(func_data, "name", "unknown")
        args = get(func_data, "arguments", Dict{String,Any}())
        # Ollama returns arguments as a JSON string, parse it
        if args isa String
            args = try
                JSON.parse(args)
            catch
                Dict{String,Any}("raw" => args)
            end
        end
        args_dict = try
            args isa AbstractDict ?
                Dict{String,Any}(String(k) => v for (k, v) in pairs(args)) :
                Dict{String,Any}()
        catch
            Dict{String,Any}()
        end
        id = get(data, "id", nothing)
        if id === nothing
            id = get(func_data, "id", nothing)
        end
        OllamaToolCall(OllamaToolCallFunction(String(name), args_dict),
                       id === nothing ? nothing : String(id))
    end

FlootyAbstract.call_name(call::OllamaToolCall) = call.function_.name
FlootyAbstract.call_arguments(call::OllamaToolCall) = call.function_.arguments
FlootyAbstract.call_id(call::OllamaToolCall) = call.id


struct ImageData <: AbstractProviderObject
    path::String        # Original file path (empty if deserialized from JSON)
    data::String        # Base64 encoded image data
end

# Constructor from file path - reads and encodes to base64
ImageData(path::String) = ImageData(path, Base64.base64encode(read(path)))

# Serialization: ImageData serializes as base64 string (just the data)
StructUtils.lower(img::ImageData) = img.data
StructUtils.lift(::Type{ImageData}, x::AbstractString) = ImageData("", String(x))


Base.string(img::ImageData) = img.data

# ImageAttachment - stores file path and loads ImageData on demand
struct ImageAttachment <: AbstractAttachment
    path::String
    mime::String
    _data::Ref{Union{ImageData, Nothing}}  # Lazy-loaded base64 data

    function ImageAttachment(path::String, mime::String="image/png")
        isfile(path) || throw(ArgumentError("File not found: $path"))
        new(path, mime, Ref{Union{ImageData, Nothing}}(nothing))
    end
end

# Attachment interface implementation
FlootyAbstract.attachment_path(att::ImageAttachment) = att.path
FlootyAbstract.attachment_type(att::ImageAttachment) = :image
FlootyAbstract.attachment_mime(att::ImageAttachment) = att.mime

# Lazy load the ImageData
function get_image_data(att::ImageAttachment)
    if att._data[] === nothing
        att._data[] = ImageData(att.path)
    end
    att._data[]
end

StructUtils.@kwdef struct OllamaMessage <: AbstractMessage
    role::String = "user"
    content::Union{String, Nothing} = nothing
    thinking::Union{String, Nothing} = nothing
    images::Union{Vector{ImageData}, Nothing} = nothing
    tool_calls::Union{Vector{OllamaToolCall}, Nothing} = nothing
    tool_name::Union{String, Nothing} = nothing
    tool_call_id::Union{String, Nothing} = nothing
    _type::String = "OllamaMessage"
end

StructUtils.fielddefaults(::StructUtils.StructStyle, ::Type{OllamaMessage}) = (
    role = "user", content = nothing, thinking = nothing, images = nothing,
    tool_calls = nothing, tool_name = nothing, tool_call_id = nothing,
    _type = "OllamaMessage",
)


# Request Types
@kwdef struct GenerateRequest <: OllamaRequest
    model::String = ""
    prompt::Union{String, Nothing} = nothing
    system::Union{String, Nothing} = nothing
    template::Union{String, Nothing} = nothing
    context::Union{Vector{Int}, Nothing} = nothing
    stream::Bool = false
    raw::Union{Bool, Nothing} = false
    format::Union{OrderedDict, Nothing} = nothing
    options::Union{Dict{String,Any}, Nothing} = nothing
    images::Union{Vector{ImageData}, Nothing} = nothing
end


@kwdef struct ChatRequest <: OllamaRequest
    model::String = "llama3.2"
    messages::Vector{OllamaMessage} = []
    stream::Bool = false
    format::Union{String, OrderedDict, Nothing} = nothing
    options::Union{Dict{String,Any}, Nothing} = nothing
    tools::Union{Vector{OllamaTool}, Nothing} = nothing
end


@kwdef struct GenerateResponse <: OllamaResponse
    response::Union{String, Nothing} = nothing
    model::Union{String, Nothing} = nothing
    created_at::Union{String, Nothing} = nothing
    done::Bool = false
    done_reason::Union{String, Nothing} = nothing
    context::Union{Vector{Int}, Nothing} = nothing
    total_duration::Union{Int, Nothing} = nothing
    load_duration::Union{Int, Nothing} = nothing
    prompt_eval_count::Union{Int, Nothing} = nothing
    prompt_eval_duration::Union{Int, Nothing} = nothing
    eval_count::Union{Int, Nothing} = nothing
    eval_duration::Union{Int, Nothing} = nothing
end


struct ChatResponse <: OllamaResponse
    message::OllamaMessage
    model::Union{String, Nothing}
    created_at::Union{String, Nothing}
    done::Bool
    total_duration::Union{Int, Nothing}
    load_duration::Union{Int, Nothing}
    prompt_eval_count::Union{Int, Nothing}
    eval_count::Union{Int, Nothing}
    eval_duration::Union{Int, Nothing}
end


FlootyAbstract.response_message(response::ChatResponse) = response.message

@kwdef struct EmbedRequest <: OllamaRequest
    model::String = ""
    input::Union{Vector{String}, String} = ""
    options::Union{Dict{String,Any}, Nothing} = nothing
end


struct EmbedResponse <: OllamaResponse
    embeddings::Vector{Vector{Float64}}
    model::Union{String, Nothing}
end


@kwdef struct ModelDetails
    parent_model::String = ""
    format::String = ""
    family::String = ""
    families::Union{Vector{String}, Nothing} = nothing
    parameter_size::String = ""
    quantization_level::String = ""
end


@kwdef struct OllamaModel <: AbstractModel
    name::String
    model::String
    modified_at::String
    size::Int64
    digest::String
    details::ModelDetails
    remote_model::Union{String, Nothing} = nothing
    remote_host::Union{String, Nothing} = nothing
    capabilities::Union{Vector{Symbol}, Nothing} = nothing
end


FlootyAbstract.model_name(model::OllamaModel) = model.name
FlootyAbstract.model_provider(model::OllamaModel) = :ollama

function Base.show(io::IO, model::OllamaModel)
    print(io, "OllamaModel(", model.name, ")")
    isempty(model.details.family) || print(io, " family=", model.details.family)
    isempty(model.details.parameter_size) || print(io, " params=", model.details.parameter_size)
    print(io, " size=", model.size, " bytes")
    !isnothing(model.remote_model) && print(io, " [remote]")
end

# Embedder implementation for ContextManager
using FlootyAbstract: AbstractEmbedder

struct OllamaEmbedder <: AbstractEmbedder
    provider::OllamaProvider
    model::String
end

function FlootyAbstract.embed(embedder::OllamaEmbedder, text::String)
    response = embed(embedder.provider, text, embedder.model)
    return response.embeddings[1]
end

function FlootyAbstract.embed(embedder::OllamaEmbedder, texts::Vector{String})
    response = embed(embedder.provider, texts, embedder.model)
    return response.embeddings
end

# ═══════════════════════════════════════════════════════════════════════
# Web Search Types
# ═══════════════════════════════════════════════════════════════════════

struct WebSearchResult <: AbstractProviderObject
    title::String
    url::String
    content::String
end


struct WebSearchResponse <: OllamaResponse
    results::Vector{WebSearchResult}
end


struct WebFetchResponse <: OllamaResponse
    title::String
    content::String
    links::Vector{String}
end



# NOTE: `LlamaCppProvider` is a real OpenAI-compatible provider (defined in
# openai/types.jl). FlootyHub serves `/v1/chat/completions`; it is NOT routed
# through the Ollama `/api/chat` NDJSON surface.

# LlamaCpp (FlootyHub) base URL registry. FlootyHub sets this when it serves;
# Flooty reads it via create_provider_instance(:llamacpp) without importing
# FlootyHub (avoids circular dependency).
const LLAMACPP_BASE_URL = Ref{String}("http://127.0.0.1:11434")
function set_llamacpp_base_url!(url::AbstractString)
    s = String(url)
    endswith(s, "/") && (s = chop(s))
    endswith(s, "/v1") && (s = s[1:end-3])
    LLAMACPP_BASE_URL[] = s
    return s
end
