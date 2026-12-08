"""
    router/interface.jl

One provider that exposes local (Hub) and remote (Compute) models under a
single namespace and routes each request to the right backend.
"""

function FlootyAbstract.provider_name(::RouterProvider)
    return :router
end

function _agent_model(agent)
    hasproperty(agent, :model) && return String(agent.model)
    error("agent has no model field")
end

function _router_local_models(p::RouterProvider)
    p.local_provider === nothing && return AbstractModel[]
    try
        return FlootyAbstract.list_provider_models(p.local_provider)
    catch e
        @debug "[Router] local model listing unavailable" exception=e
        return AbstractModel[]
    end
end

function _router_remote_models(p::RouterProvider)
    p.remote_provider === nothing && return FlootyComputeModel[]
    try
        return FlootyAbstract.list_provider_models(p.remote_provider)
    catch e
        @warn "[Router] remote model listing failed" exception=e
        return FlootyComputeModel[]
    end
end

function FlootyAbstract.list_provider_models(p::RouterProvider)
    models = RouterModel[]
    seen = Set{String}()

    for m in _router_local_models(p)
        raw = String(FlootyAbstract.model_name(m))
        name = isempty(p.local_prefix) ? raw : "$(p.local_prefix):$raw"
        name in seen && continue
        push!(seen, name)
        push!(models, RouterModel(name=name, backend=:local, model=raw,
                                  original_provider=string(FlootyAbstract.model_provider(m))))
    end

    for m in _router_remote_models(p)
        raw = String(FlootyAbstract.model_name(m))
        peer_id = hasproperty(m, :peer_id) ? m.peer_id : nothing
        name = if peer_id !== nothing && !isempty(String(peer_id))
            "$(p.remote_prefix):$(peer_id)/$raw"
        elseif isempty(p.remote_prefix)
            raw
        else
            "$(p.remote_prefix):$raw"
        end
        name in seen && continue
        push!(seen, name)
        push!(models, RouterModel(name=name, backend=:remote, model=raw,
                                  peer_id=peer_id,
                                  original_provider="remote"))
    end

    return models
end

function _router_target(p::RouterProvider, model::AbstractString)
    value = String(model)
    if startswith(value, "$(p.remote_prefix):") || startswith(value, "p2p:") ||
       startswith(value, "compute:") || startswith(value, "flootycompute:")
        return :remote, value
    end
    if startswith(value, "$(p.local_prefix):")
        return :local, value[(length(p.local_prefix) + 2):end]
    end

    # Bare names: prefer local, then remote.
    for m in _router_local_models(p)
        FlootyAbstract.model_name(m) == value && return :local, value
    end
    return :remote, value
end

function FlootyAbstract.create_stream(p::RouterProvider, model::String,
                                      messages::Vector{<:FlootyAbstract.AbstractMessage},
                                      stream::Bool=false, format=nothing,
                                      options=nothing, tools=nothing)
    backend, target = _router_target(p, model)
    if backend === :local
        p.local_provider === nothing && error("Router has no local provider for model $model")
        return FlootyAbstract.create_stream(p.local_provider, target, messages;
                                            stream=stream, format=format,
                                            options=options, tools=tools)
    end
    p.remote_provider === nothing && error("Router has no remote provider for model $model")
    return FlootyAbstract.create_stream(p.remote_provider, target, messages;
                                        stream=stream, format=format,
                                        options=options, tools=tools)
end

function FlootyAbstract.chat_stream(p::RouterProvider, model::String,
                                    messages::Vector{<:FlootyAbstract.AbstractMessage},
                                    stream::Bool=false, format=nothing,
                                    options=nothing, tools=nothing)
    backend, target = _router_target(p, model)
    if backend === :local
        p.local_provider === nothing && error("Router has no local provider for model $model")
        return FlootyAbstract.chat_stream(p.local_provider, target, messages;
                                          stream=stream, format=format,
                                          options=options, tools=tools)
    end
    p.remote_provider === nothing && error("Router has no remote provider for model $model")
    return FlootyAbstract.chat_stream(p.remote_provider, target, messages;
                                      stream=stream, format=format,
                                      options=options, tools=tools)
end

function FlootyAbstract.chat(p::RouterProvider, agent::FlootyAbstract.AbstractAgent,
                             messages::Vector{<:FlootyAbstract.AbstractMessage};
                             tools::Vector{<:FlootyAbstract.AbstractTool}=FlootyAbstract.AbstractTool[],
                             stream::Bool=false)
    backend, target = _router_target(p, _agent_model(agent))
    tool_arg = isempty(tools) ? nothing : tools
    if backend === :local
        p.local_provider === nothing && error("Router has no local provider")
        return FlootyAbstract.chat_stream(p.local_provider, target, messages;
                                          stream=stream, tools=tool_arg)
    end
    p.remote_provider === nothing && error("Router has no remote provider")
    return FlootyAbstract.chat_stream(p.remote_provider, target, messages;
                                      stream=stream, tools=tool_arg)
end

function FlootyStreams.chat(p::RouterProvider, messages::Vector{OllamaMessage},
                            model::String, stream::Bool=false,
                            format::Union{Nothing,String,OrderedDict}=nothing,
                            options::Union{Nothing,Dict{String,Any}}=nothing,
                            tools::Union{Vector{OllamaTool},Nothing}=nothing)
    backend, target = _router_target(p, model)
    if backend === :local
        p.local_provider === nothing && error("Router has no local provider for model $model")
        return FlootyStreams.chat(p.local_provider, messages, target, stream, format, options, tools)
    end
    p.remote_provider === nothing && error("Router has no remote provider for model $model")
    return FlootyStreams.chat(p.remote_provider, messages, target, stream, format, options, tools)
end

function FlootyAbstract.create_message(p::RouterProvider, role::String, content::String; kwargs...)
    p.local_provider !== nothing && return FlootyAbstract.create_message(p.local_provider, role, content; kwargs...)
    return OllamaMessage(role=role, content=content)
end

function FlootyAbstract.create_message(p::RouterProvider, role::String, content::String,
                                       attachments::Vector{<:FlootyAbstract.AbstractAttachment})
    p.local_provider !== nothing && return FlootyAbstract.create_message(p.local_provider, role, content, attachments)
    return OllamaMessage(role=role, content=content)
end

function FlootyAbstract.build_tool(tool::FlootyAbstract.AbstractTool, p::RouterProvider; kwargs...)
    p.local_provider !== nothing && return FlootyAbstract.build_tool(tool, p.local_provider; kwargs...)
    return FlootyAbstract.build_tool(tool, OllamaProvider(); kwargs...)
end

function FlootyStreams.start_provider(p::RouterProvider)
    ok = true
    p.local_provider !== nothing && (ok = FlootyStreams.start_provider(p.local_provider) && ok)
    p.remote_provider !== nothing && (ok = FlootyStreams.start_provider(p.remote_provider) && ok)
    return ok
end

function FlootyStreams.stop_provider(p::RouterProvider)
    ok = true
    p.remote_provider !== nothing && (ok = FlootyStreams.stop_provider(p.remote_provider) && ok)
    p.local_provider !== nothing && (ok = FlootyStreams.stop_provider(p.local_provider) && ok)
    return ok
end

function FlootyAbstract.set_inference_api_url(p::RouterProvider, url::String)
    p.local_provider === nothing && return -1
    return FlootyAbstract.set_inference_api_url(p.local_provider, url)
end

function FlootyAbstract.create_provider_instance(::Val{:router}; config::Dict{Symbol,Any}=Dict{Symbol,Any}())
    return RouterProvider(
        local_provider = get(config, :local, get(config, :local_provider, nothing)),
        remote_provider = get(config, :remote, get(config, :compute, get(config, :remote_provider, nothing))),
        local_prefix = get(config, :local_prefix, "hub"),
        remote_prefix = get(config, :remote_prefix, "p2p"),
    )
end

# SystemOne: route the decision request to the backend that owns the model.
function FlootyStreams.systemone(p::RouterProvider, model::String, state, questions;
                                 images = nothing, keep_alive = nothing)
    backend, target = _router_target(p, model)
    prov = backend === :local ? p.local_provider : p.remote_provider
    prov === nothing && error("Router has no $(backend) provider for model $model")
    return FlootyStreams.systemone(prov, target, state, questions;
                                   images = images, keep_alive = keep_alive)
end

# Raw systemone (node path): forward the request dict to the owning backend and
# return the raw answer dict, bypassing client-side typed validation.
function FlootyStreams.systemone_raw(p::RouterProvider, model::String,
                                     payload::AbstractDict)
    backend, target = _router_target(p, model)
    if backend === :local
        prov = p.local_provider
        prov === nothing && error("Router has no local provider for model $model")
        prov isa OpenAIProvider ||
            error("local provider does not support systemone")
        body = Dict{String,Any}(payload)
        body["model"] = target
        url = string(prov.baseURL, "/systemone")
        resp = HTTP.post(url, _openai_headers(prov), JSON.json(body);
                         readtimeout = prov.timeout * 1000, retry = false)
        return JSON.parse(String(resp.body); dicttype = Dict{String,Any})
    end
    prov = p.remote_provider
    prov === nothing && error("Router has no remote provider for model $model")
    return FlootyStreams.systemone_raw(prov, target, payload)
end
