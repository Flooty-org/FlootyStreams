FlootyAbstract.role(msg::OllamaMessage) = msg.role
FlootyAbstract.content(msg::OllamaMessage) = msg.content

FlootyAbstract.create_message(provider::OllamaProvider, role::String, content::String; tool_name::Union{String,Nothing}=nothing) =
    OllamaMessage(role=role, content=content, tool_name=tool_name)

FlootyAbstract.create_message(provider::OllamaProvider, role::String, content::String, images::Vector{<:AbstractProviderObject}) =
    OllamaMessage(role=role, content=content, images=convert(Vector{ImageData}, images))

# New interface: create message with attachments (ImageAttachment, etc.)
FlootyAbstract.create_message(provider::OllamaProvider, role::String, content::String, attachments::Vector{<:AbstractAttachment}) =
    OllamaMessage(role=role, content=content, images=[get_image_data(att) for att in attachments])

FlootyAbstract.create_image_data(provider::OllamaProvider, path::String) = ImageData(path)

FlootyAbstract.images(msg::OllamaMessage) = msg.images
FlootyAbstract.tool_calls(msg::OllamaMessage) = msg.tool_calls

# Create ImageAttachment objects from file paths
FlootyAbstract.create_attachments(provider::OllamaProvider, paths::Vector{String}, mime_types::Vector{String}) =
    [ImageAttachment(path, mime) for (path, mime) in zip(paths, mime_types)]

function FlootyAbstract.create_provider_instance(::Val{:ollama}; config::Dict{Symbol, Any} = Dict{Symbol, Any}())
    baseURL = get(config, :baseURL, "http://localhost:11434")
    timeout = get(config, :timeout, 120)
    api_key = get(config, :apiKey, get(config, :api_key, nothing))
    return OllamaProvider(; baseURL = baseURL, timeout = timeout, apiKey = api_key)
end

FlootyAbstract.provider_name(provider::OllamaProvider) = :ollama

FlootyAbstract.list_provider_models(provider::OllamaProvider) = list(provider).models

function FlootyAbstract.list_provider_models(::Val{:ollama}, config::Dict{Symbol,Any})
    baseURL = get(config, :baseURL, "http://localhost:11434")
    timeout = get(config, :timeout, 120)
    api_key = get(config, :apiKey, get(config, :api_key, nothing))
    ttl = get(config, :cache_ttl, DEFAULT_CACHE_TTL)

    # Use cached model list if available
    cache_key = "ollama:$baseURL:$timeout"
    cached, hit = get_cached_models(cache_key, ttl)
    if hit
        return cached
    end

    # Fetch fresh models
    provider = OllamaProvider(; baseURL=baseURL, timeout=timeout, apiKey=api_key)
    response = list(provider)
    models = response.models

    cache_models(cache_key, models)
    return models
end

FlootyAbstract.create_embedder(provider::OllamaProvider, model::String; kwargs...) =
    OllamaEmbedder(provider, model)

function FlootyAbstract.create_stream(provider::OllamaProvider, model::String, messages::Vector{<:AbstractMessage},
    stream::Bool=false,
    format::Union{Nothing, OrderedDict}=nothing,
    options::Union{Nothing, Dict{String,Any}}=nothing,
    tools::Union{Vector{<:AbstractTool}, Nothing}=nothing)
    # Convert AbstractMessage to OllamaMessage
    ollama_messages = [m isa OllamaMessage ? m : OllamaMessage(role=role(m), content=content(m)) for m in messages]
    # Tools should already be OllamaTool from FlootyAgents
    ollama_tools = tools === nothing ? nothing : convert(Vector{OllamaTool}, tools)
    chat(provider, ollama_messages, model, stream, format, options, ollama_tools)
end

function FlootyAbstract.chat_stream(provider::OllamaProvider, model::String, messages::Vector{<:AbstractMessage},
    stream::Bool=false,
    format::Union{Nothing, OrderedDict}=nothing,
    options::Union{Nothing, Dict{String,Any}}=nothing,
    tools::Union{Vector{<:AbstractTool}, Nothing}=nothing)
    # Convert AbstractMessage to OllamaMessage
    ollama_messages = [m isa OllamaMessage ? m : OllamaMessage(role=role(m), content=content(m)) for m in messages]
    # Convert tools to OllamaTool using build_tool
    ollama_tools = if tools === nothing
        nothing
    else
        map(t -> FlootyAbstract.build_tool(t, provider), tools)
    end
    chat(provider, ollama_messages, model, stream, format, options, ollama_tools)
end

FlootyAbstract.create_provider_instance(::Val{:llamacpp}; config::Dict{Symbol, Any} = Dict{Symbol, Any}()) = LlamaCppProvider(baseURL = LLAMACPP_BASE_URL[])
