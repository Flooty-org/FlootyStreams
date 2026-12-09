using FlootyAbstract: OpenAICompatibleProvider

# Strata (local OpenAI-compatible server, e.g. http://127.0.0.1:8090)
mutable struct StrataProvider <: OpenAICompatibleProvider
    baseURL::String
    apiKey::String
    timeout::Int64

    function StrataProvider(; baseURL::String="http://127.0.0.1:8090/v1", apiKey::String="", timeout::Int64=120)
        new(rstrip(baseURL, '/'), apiKey, timeout)
    end
end

FlootyAbstract.provider_name(provider::StrataProvider) = :strata

function FlootyAbstract.create_provider_instance(::Val{:strata}; config::Dict{Symbol, Any} = Dict{Symbol, Any}())
    StrataProvider(
        baseURL = get(config, :baseURL, "http://127.0.0.1:8090/v1"),
        apiKey = get(config, :apiKey, get(ENV, "STRATA_API_KEY", "")),
        timeout = get(config, :timeout, 120)
    )
end

function FlootyAbstract.list_provider_models(::Val{:strata}, config::Dict{Symbol,Any})
    baseURL = get(config, :baseURL, "http://127.0.0.1:8090/v1")
    apiKey = get(config, :apiKey, get(ENV, "STRATA_API_KEY", ""))
    timeout = get(config, :timeout, 120)
    ttl = get(config, :cache_ttl, DEFAULT_CACHE_TTL)

    cache_key = "strata:$(baseURL):$(length(apiKey))"
    cached, hit = get_cached_models(cache_key, ttl)
    if hit
        return cached
    end

    provider = StrataProvider(; baseURL=baseURL, apiKey=apiKey, timeout=timeout)
    models = list(provider)

    cache_models(cache_key, models)
    return models
end

FlootyAbstract.list_provider_models(provider::StrataProvider) = list(provider)

FlootyAbstract.create_message(provider::StrataProvider, role::String, content::String; kwargs...) =
    OpenAIMessage(role=role, content=content)

FlootyAbstract.create_message(provider::StrataProvider, role::String, content::String,
                              attachments::Vector{<:AbstractAttachment}; kwargs...) =
    FlootyAbstract.create_message(OpenAIProvider(baseURL=provider.baseURL,
                                                 apiKey=provider.apiKey,
                                                 timeout=provider.timeout),
                                  role, content, attachments; kwargs...)

FlootyAbstract.create_image_data(provider::StrataProvider, path::String) =
    OpenAIImageContent("data:image/png;base64,$(Base64.base64encode(read(path)))")

FlootyAbstract.create_attachments(provider::StrataProvider, paths::Vector{String}, mime_types::Vector{String}) =
    FlootyAbstract.create_attachments(OpenAIProvider(baseURL=provider.baseURL,
                                                     apiKey=provider.apiKey,
                                                     timeout=provider.timeout),
                                      paths, mime_types)

FlootyAbstract.create_embedder(provider::StrataProvider, model::String; kwargs...) =
    OpenAIEmbedder(OpenAIProvider(baseURL=provider.baseURL,
                                  apiKey=provider.apiKey,
                                  timeout=provider.timeout), model)

function FlootyAbstract.build_tool(tool::AbstractTool, provider::StrataProvider)
    FlootyAbstract.build_tool(tool, OpenAIProvider(baseURL=provider.baseURL,
                                                   apiKey=provider.apiKey,
                                                   timeout=provider.timeout))
end

function FlootyAbstract.create_stream(provider::StrataProvider, model::String,
                                      messages::Vector{<:AbstractMessage},
                                      stream::Bool=false;
                                      temperature::Union{Float64,Nothing}=nothing,
                                      tools::Union{Vector{<:AbstractTool},Nothing}=nothing,
                                      tool_choice::Union{String,Nothing}=nothing,
                                      kwargs...)
    openai_messages = OpenAIMessage[]
    for m in messages
        if m isa OpenAIMessage
            push!(openai_messages, m)
        else
            push!(openai_messages, OpenAIMessage(role=FlootyAbstract.role(m),
                                                 content=FlootyAbstract.content(m)))
        end
    end
    openai_tools = tools === nothing ? nothing :
        map(t -> FlootyAbstract.build_tool(t, provider), tools)
    return chat(provider, openai_messages, model, stream;
                temperature=temperature,
                tools=openai_tools,
                tool_choice=tool_choice,
                kwargs...)
end

function FlootyAbstract.chat_stream(provider::StrataProvider, model::String,
                                    messages::Vector{<:AbstractMessage},
                                    stream::Bool=false, format=nothing, options=nothing, tools=nothing)
    return FlootyAbstract.create_stream(provider, model, messages, stream; tools=tools)
end
