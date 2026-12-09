using FlootyAbstract: OpenAICompatibleProvider

FlootyAbstract.provider_name(::OpenRouterProvider) = :openrouter

function FlootyAbstract.create_provider_instance(::Val{:openrouter}; config::Dict{Symbol,Any}=Dict{Symbol,Any}())
    OpenRouterProvider(
        baseURL = get(config, :baseURL, "https://openrouter.ai/api/v1"),
        apiKey = get(config, :apiKey, get(ENV, "OPENROUTER_API_KEY", "")),
        timeout = get(config, :timeout, 120),
        siteUrl = get(config, :siteUrl, get(ENV, "OPENROUTER_SITE_URL", "")),
        siteName = get(config, :siteName, get(ENV, "OPENROUTER_SITE_NAME", ""))
    )
end

function FlootyAbstract.list_provider_models(::Val{:openrouter}, config::Dict{Symbol,Any})
    baseURL = get(config, :baseURL, "https://openrouter.ai/api/v1")
    apiKey = get(config, :apiKey, get(ENV, "OPENROUTER_API_KEY", ""))
    timeout = get(config, :timeout, 120)
    ttl = get(config, :cache_ttl, DEFAULT_CACHE_TTL)

    cache_key = "openrouter:$(baseURL):$(length(apiKey))"
    cached, hit = get_cached_models(cache_key, ttl)
    hit && return cached

    provider = OpenRouterProvider(; baseURL=baseURL, apiKey=apiKey, timeout=timeout)
    models = try
        list(provider)
    catch err
        @warn "Failed to list OpenRouter models" exception=err
        OpenAIModel[
            OpenAIModel("stealth/crouton-alpha", "model", 0, "openrouter"),
        ]
    end
    cache_models(cache_key, models)
    return models
end

FlootyAbstract.list_provider_models(provider::OpenRouterProvider) = list(provider)

FlootyAbstract.create_message(provider::OpenRouterProvider, role::String, content::String; kwargs...) =
    OpenAIMessage(role=role, content=content)

FlootyAbstract.create_message(provider::OpenRouterProvider, role::String, content::String,
                              images::Vector{<:AbstractProviderObject}; kwargs...) =
    OpenAIMessage(role=role, content=content)

FlootyAbstract.create_message(provider::OpenRouterProvider, role::String, content::String,
                              attachments::Vector{<:AbstractAttachment}; kwargs...) =
    FlootyAbstract.create_message(OpenAIProvider(baseURL=provider.baseURL,
                                                 apiKey=provider.apiKey,
                                                 timeout=provider.timeout),
                                  role, content, attachments; kwargs...)

FlootyAbstract.create_image_data(provider::OpenRouterProvider, path::String) =
    OpenAIImageContent("data:image/png;base64,$(Base64.base64encode(read(path)))")

FlootyAbstract.create_attachments(provider::OpenRouterProvider, paths::Vector{String}, mime_types::Vector{String}) =
    FlootyAbstract.create_attachments(OpenAIProvider(baseURL=provider.baseURL,
                                                     apiKey=provider.apiKey,
                                                     timeout=provider.timeout),
                                      paths, mime_types)

FlootyAbstract.create_embedder(provider::OpenRouterProvider, model::String; kwargs...) =
    OpenAIEmbedder(OpenAIProvider(baseURL=provider.baseURL,
                                  apiKey=provider.apiKey,
                                  timeout=provider.timeout), model)

function FlootyAbstract.build_tool(tool::AbstractTool, provider::OpenRouterProvider)
    FlootyAbstract.build_tool(tool, OpenAIProvider(baseURL=provider.baseURL,
                                                   apiKey=provider.apiKey,
                                                   timeout=provider.timeout))
end

function _openrouter_messages(messages::Vector{<:AbstractMessage})
    openai_messages = OpenAIMessage[]
    for m in messages
        if m isa OpenAIMessage
            push!(openai_messages, m)
        else
            push!(openai_messages, OpenAIMessage(role=FlootyAbstract.role(m),
                                                 content=FlootyAbstract.content(m)))
        end
    end
    return openai_messages
end

function _openrouter_tools(tools, provider::OpenRouterProvider)
    tools === nothing && return nothing
    return map(t -> FlootyAbstract.build_tool(t, provider), tools)
end

function FlootyAbstract.create_stream(provider::OpenRouterProvider, model::String,
                                      messages::Vector{<:AbstractMessage},
                                      stream::Bool=false;
                                      temperature::Union{Float64,Nothing}=nothing,
                                      tools::Union{Vector{<:AbstractTool},Nothing}=nothing,
                                      tool_choice::Union{String,Nothing}=nothing,
                                      kwargs...)
    return chat(provider, _openrouter_messages(messages), model, stream;
                temperature=temperature,
                tools=_openrouter_tools(tools, provider),
                tool_choice=tool_choice,
                kwargs...)
end

function FlootyAbstract.chat_stream(provider::OpenRouterProvider, model::String,
                                    messages::Vector{<:AbstractMessage},
                                    stream::Bool=false, format=nothing, options=nothing, tools=nothing)
    return FlootyAbstract.create_stream(provider, model, messages, stream; tools=tools)
end
