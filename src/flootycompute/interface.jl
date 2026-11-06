"""
    flootycompute/interface.jl

FlootyAbstract provider implementation backed by FlootyCompute (Rust/iroh).

FlootyCompute is a transport. This provider speaks the peer's native inference
shape (OpenAI chat completions) so messages, tools, format, and options survive
the hop. It never assumes the peer is running Ollama.
"""

import FlootyCompute

# ─── Lifecycle ─────────────────────────────────────────────────────────

function FlootyStreams.start_provider(p::FlootyComputeProvider)
    p.nodeRunning && return true
    try
        FlootyCompute.initLibrary()
    catch e
        @warn "[FlootyCompute] native library unavailable" exception=e
        return false
    end

    models = _local_model_names(p)
    rc = try
        FlootyCompute.startDaemon(
            p.p2pPort;
            apiPort=p.apiPort,
            models=models,
            bootstrapPeers=p.bootstrap_peers,
            keyFile=p.keyFile,
            membershipSecret=p.membership_secret,
            enableRelay=p.enableRelay,
            discoveryTopic=p.discoveryTopic,
            enableMdns=p.enableMdns,
        )
    catch e
        @warn "[FlootyCompute] startDaemon failed" exception=e
        return false
    end

    if rc != 0
        @warn "[FlootyCompute] startDaemon returned nonzero" rc
        return false
    end

    p.nodeRunning = true
    p.nodeId = try
        String(FlootyCompute.getNodeId())
    catch
        ""
    end

    # A node that serves models must point the transport at a real local
    # inference endpoint. There is deliberately no Ollama fallback: if the
    # caller did not configure an endpoint, the node advertises no models.
    if !isempty(strip(something(p.local_api_url, "")))
        p.apiUrl = String(p.local_api_url)
        try
            FlootyCompute.setApiUrl(p.apiUrl)
            @info "[FlootyCompute] inference forwarding configured" url=p.apiUrl
        catch e
            @warn "[FlootyCompute] setApiUrl failed" exception=e
        end
    else
        p.apiUrl = nothing
    end

    GLOBAL_FLOOTYCOMPUTE_PROVIDER[] = p
    @info "[FlootyCompute] node started" nodeId=p.nodeId p2pPort=p.p2pPort
    return true
end

function FlootyStreams.stop_provider(p::FlootyComputeProvider)
    p.nodeRunning || return true
    ok = try
        FlootyCompute.stopDaemon() == 0
    catch e
        @warn "[FlootyCompute] stopDaemon failed" exception=e
        false
    end
    p.nodeRunning = false
    GLOBAL_FLOOTYCOMPUTE_PROVIDER[] === p && (GLOBAL_FLOOTYCOMPUTE_PROVIDER[] = nothing)
    return ok
end

function FlootyAbstract.provider_name(::FlootyComputeProvider)
    return :flootycompute
end

function FlootyAbstract.set_inference_api_url(p::FlootyComputeProvider, url::String)
    p.local_api_url = url
    p.apiUrl = url
    p.nodeRunning || return 0
    try
        return FlootyCompute.setApiUrl(url)
    catch e
        @warn "[FlootyCompute] setApiUrl failed" exception=e
        return -1
    end
end

# ─── Discovery ─────────────────────────────────────────────────────────

function _json_or_empty(f)
    try
        return JSON3.read(f())
    catch e
        @warn "[FlootyCompute] discovery call failed" exception=e
        return nothing
    end
end

"""
    discover_peers(p) -> Vector{NamedTuple}

Returns discovered peers as `(peer_id, models)` named tuples.
"""
function discover_peers(p::FlootyComputeProvider)
    p.nodeRunning || return NamedTuple[]
    nodes = _json_or_empty(FlootyCompute.getDiscoveredNodes)
    nodes === nothing && return NamedTuple[]
    peers = NamedTuple[]
    for (peer_id, info) in pairs(nodes)
        models = try
            get(info, :model_names, String[])
        catch
            String[]
        end
        push!(peers, (peer_id=String(peer_id), models=String[String(m) for m in models]))
    end
    return peers
end

function find_peer_with_model(peers, model::String)
    for peer in peers
        model in peer.models && return peer
    end
    return nothing
end

function _split_peer_model(model::AbstractString)
    value = String(model)
    for prefix in ("p2p:", "compute:", "flootycompute:")
        startswith(value, prefix) || continue
        rest = value[(length(prefix) + 1):end]
        slash = findfirst('/', rest)
        slash === nothing && return nothing, rest
        return rest[1:(slash - 1)], rest[(slash + 1):end]
    end
    return nothing, value
end

function _select_peer(p::FlootyComputeProvider, model::AbstractString)
    peer_id, remote_model = _split_peer_model(model)
    peers = discover_peers(p)
    if peer_id !== nothing
        for peer in peers
            peer.peer_id == peer_id && return peer, remote_model
        end
        return nothing, remote_model
    end
    candidates = [q for q in peers if remote_model in q.models]
    isempty(candidates) && (candidates = peers)
    isempty(candidates) && return nothing, remote_model
    return candidates[1], remote_model
end

# ─── Wire format ───────────────────────────────────────────────────────

function _openai_tool_call(call)
    name = try
        FlootyAbstract.call_name(call)
    catch
        "unknown"
    end
    args = try
        FlootyAbstract.call_arguments(call)
    catch
        Dict{String,Any}()
    end
    args_json = args isa AbstractString ? String(args) : JSON3.write(args)
    id = try
        FlootyAbstract.call_id(call)
    catch
        nothing
    end
    d = Dict{String,Any}(
        "type" => "function",
        "function" => Dict{String,Any}("name" => String(name), "arguments" => args_json),
    )
    id === nothing || (d["id"] = String(id))
    return d
end

function _openai_message(m)
    d = Dict{String,Any}(
        "role" => String(FlootyAbstract.role(m)),
        "content" => something(FlootyAbstract.content(m), ""),
    )
    if m isa OllamaMessage && m.thinking !== nothing && !isempty(strip(m.thinking))
        d["reasoning_content"] = String(m.thinking)
    end
    tcs = FlootyAbstract.tool_calls(m)
    if tcs !== nothing && !isempty(tcs)
        d["tool_calls"] = [_openai_tool_call(tc) for tc in tcs]
    end
    if m isa OllamaMessage
        m.tool_name === nothing || (d["tool_name"] = m.tool_name)
        m.tool_call_id === nothing || (d["tool_call_id"] = m.tool_call_id)
    end
    return d
end

function _openai_tool(tool)
    params = try
        FlootyAbstract.tool_parameters(tool)
    catch
        nothing
    end
    schema = if params isa Vector{FlootyBase.ToolParameter}
        FlootyStreams.tool_parameters_to_dict(params)
    elseif params isa AbstractDict
        params
    else
        Dict{String,Any}("type" => "object", "properties" => Dict{String,Any}(), "required" => String[])
    end
    return Dict{String,Any}(
        "type" => "function",
        "function" => Dict{String,Any}(
            "name" => String(FlootyAbstract.tool_name(tool)),
            "description" => String(FlootyAbstract.tool_description(tool)),
            "parameters" => schema,
        ),
    )
end

function _openai_payload(model::AbstractString, messages;
                        stream::Bool=false, format=nothing, options=nothing, tools=nothing)
    payload = Dict{String,Any}(
        "model" => String(model),
        "messages" => [_openai_message(m) for m in messages],
        # The transport is a single request/response round-trip. Streaming is
        # synthesized locally by the provider so callers still get a channel.
        "stream" => false,
    )
    if options !== nothing
        for (k, v) in options
            key = String(k) == "num_predict" ? "max_tokens" : String(k)
            payload[key] = v
        end
    end
    if format !== nothing
        if format == "json"
            payload["response_format"] = Dict("type" => "json_object")
        elseif format isa AbstractDict
            payload["response_format"] = Dict("type" => "json_schema", "json_schema" => format)
        end
    end
    if tools !== nothing && !isempty(tools)
        payload["tools"] = [_openai_tool(t) for t in tools]
    end
    return payload
end

# ─── Response parsing ──────────────────────────────────────────────────

function _error_response(msg::AbstractString)
    return ChatResponse(
        OllamaMessage(role="assistant", content="Error: $msg"),
        nothing, nothing, true, nothing, nothing, nothing, nothing, nothing,
    )
end

function _plain_value(value)
    if value isa AbstractDict
        return Dict{String,Any}(String(k) => _plain_value(v) for (k, v) in pairs(value))
    elseif value isa AbstractVector
        return [_plain_value(v) for v in value]
    else
        return value
    end
end

function _ollama_tool_calls(raw)
    raw === nothing && return nothing
    calls = OllamaToolCall[]
    for call in raw
        data = _plain_value(call)
        push!(calls, OllamaToolCall(data))
    end
    return isempty(calls) ? nothing : calls
end

function _parse_inference_response(raw::AbstractString)
    text = strip(String(raw))
    startswith(text, "Error: ") && return _error_response(strip(text[8:end]))
    data = try
        JSON3.read(text)
    catch e
        return _error_response("Could not parse FlootyCompute response: $e")
    end

    status = get(data, :status, nothing)
    if status !== nothing && String(status) == "error"
        return _error_response(String(get(data, :message, "unknown peer error")))
    end

    # OpenAI chat completions: {"choices":[{"message":{...}}]}
    choices = get(data, :choices, nothing)
    if choices !== nothing && !isempty(choices)
        choice = choices[1]
        msg = get(choice, :message, nothing)
        msg === nothing && return _error_response("peer returned no message")
        content = get(msg, :content, nothing)
        thinking = get(msg, :reasoning_content, get(msg, :reasoning, get(msg, :thinking, nothing)))
        calls = _ollama_tool_calls(get(msg, :tool_calls, nothing))
        usage = get(data, :usage, nothing)
        return ChatResponse(
            OllamaMessage(
                role=String(get(msg, :role, "assistant")),
                content=content === nothing ? "" : String(content),
                thinking=thinking === nothing ? nothing : String(thinking),
                tool_calls=calls,
            ),
            get(data, :model, nothing),
            nothing, true, nothing, nothing,
            usage === nothing ? nothing : get(usage, :prompt_tokens, nothing),
            usage === nothing ? nothing : get(usage, :completion_tokens, nothing),
            nothing,
        )
    end

    # Ollama chat: {"message":{"content":...}}
    msg = get(data, :message, nothing)
    if msg isa AbstractDict
        calls = _ollama_tool_calls(get(msg, :tool_calls, nothing))
        thinking = get(msg, :thinking, nothing)
        return ChatResponse(
            OllamaMessage(
                role=String(get(msg, :role, "assistant")),
                content=String(get(msg, :content, "")),
                thinking=thinking === nothing ? nothing : String(thinking),
                tool_calls=calls,
            ),
            get(data, :model, nothing),
            nothing, true, nothing, nothing,
            get(data, :prompt_eval_count, nothing),
            get(data, :eval_count, nothing),
            nothing,
        )
    end

    content = get(data, :content, nothing)
    content === nothing && (content = get(data, :response, text))
    return ChatResponse(
        OllamaMessage(role="assistant", content=String(content)),
        nothing, nothing, true, nothing, nothing, nothing, nothing, nothing,
    )
end

# ─── Chat ──────────────────────────────────────────────────────────────

function _compute_chat(p::FlootyComputeProvider, model::AbstractString, messages;
                       stream::Bool=false, format=nothing, options=nothing, tools=nothing)
    p.nodeRunning || FlootyStreams.start_provider(p)
    peer, remote_model = _select_peer(p, model)
    if peer === nothing
        resp = _error_response("No FlootyCompute peer available for model $model")
        return stream ? _single_chunk(resp) : resp
    end

    payload = _openai_payload(remote_model, messages;
                              stream=false, format=format, options=options, tools=tools)
    raw = try
        FlootyCompute.sendInferenceJson(peer.peer_id, JSON3.write(payload))
    catch e
        resp = _error_response("FlootyCompute request failed: $e")
        return stream ? _single_chunk(resp) : resp
    end
    resp = _parse_inference_response(raw)
    return stream ? _single_chunk(resp) : resp
end

function _single_chunk(resp::ChatResponse)
    return Channel{ChatResponse}(1) do ch
        put!(ch, resp)
    end
end

function FlootyAbstract.create_stream(p::FlootyComputeProvider, model::String,
                                      messages::Vector{<:FlootyAbstract.AbstractMessage},
                                      stream::Bool=false, format=nothing,
                                      options=nothing, tools=nothing)
    return _compute_chat(p, model, messages; stream=stream, format=format,
                         options=options, tools=tools)
end

function FlootyAbstract.chat_stream(p::FlootyComputeProvider, model::String,
                                    messages::Vector{<:FlootyAbstract.AbstractMessage},
                                    stream::Bool=false, format=nothing,
                                    options=nothing, tools=nothing)
    return _compute_chat(p, model, messages; stream=stream, format=format,
                         options=options, tools=tools)
end

function FlootyStreams.chat(p::FlootyComputeProvider,
                            messages::Vector{OllamaMessage}, model::String,
                            stream::Bool=false,
                            format::Union{Nothing,String,OrderedDict}=nothing,
                            options::Union{Nothing,Dict{String,Any}}=nothing,
                            tools::Union{Vector{OllamaTool},Nothing}=nothing)
    return _compute_chat(p, model, messages; stream=stream, format=format,
                         options=options, tools=tools)
end

function FlootyAbstract.chat(p::FlootyComputeProvider,
                             agent::FlootyAbstract.AbstractAgent,
                             messages::Vector{<:FlootyAbstract.AbstractMessage};
                             tools::Vector{<:FlootyAbstract.AbstractTool}=FlootyAbstract.AbstractTool[],
                             stream::Bool=false)
    return _compute_chat(p, agent.model, messages; stream=stream,
                         tools=isempty(tools) ? nothing : tools)
end

# ─── Local models ──────────────────────────────────────────────────────

function _local_model_names(p::FlootyComputeProvider)
    # A node can only advertise models it can actually serve. Serving requires
    # a configured local inference endpoint; there is no implicit Ollama.
    isempty(strip(something(p.local_api_url, ""))) && return String[]
    isempty(p.model_names) || return Base.copy(p.model_names)
    p.wrapped === nothing && return String[]
    try
        return String[FlootyAbstract.model_name(m) for m in FlootyAbstract.list_provider_models(p.wrapped)]
    catch e
        @warn "[FlootyCompute] could not list wrapped models" exception=e
        return String[]
    end
end

function FlootyAbstract.list_provider_models(p::FlootyComputeProvider)
    models = FlootyComputeModel[]
    seen = Set{String}()

    for name in _local_model_names(p)
        name in seen && continue
        push!(seen, name)
        push!(models, FlootyComputeModel(
            name = name,
            original_provider = p.wrapped === nothing ? "flootycompute" :
                                string(FlootyAbstract.provider_name(p.wrapped)),
            peer_id = p.nodeId,
        ))
    end

    for peer in discover_peers(p)
        for name in peer.models
            name in seen && continue
            push!(seen, name)
            push!(models, FlootyComputeModel(
                name = name,
                original_provider = "remote",
                peer_id = peer.peer_id,
            ))
        end
    end

    return models
end

function FlootyAbstract.build_tool(tool::FlootyAbstract.AbstractTool, p::FlootyComputeProvider; model=nothing, kwargs...)
    p.wrapped !== nothing && return FlootyAbstract.build_tool(tool, p.wrapped; model=model, kwargs...)
    return FlootyAbstract.build_tool(tool, OllamaProvider(); model=model, kwargs...)
end

function FlootyAbstract.create_provider_instance(::Val{:flootycompute}; config::Dict{Symbol,Any}=Dict{Symbol,Any}())
    existing = GLOBAL_FLOOTYCOMPUTE_PROVIDER[]
    (existing !== nothing && existing.nodeRunning) && return existing

    return FlootyComputeProvider(
        bootstrap_node = get(config, :bootstrap_node, false),
        bootstrap_peers = get(config, :bootstrap_peers, String[]),
        p2pPort = get(config, :p2pPort, get(config, :p2p_port, 0)),
        apiPort = get(config, :apiPort, get(config, :api_port, 0)),
        discoveryTopic = get(config, :discovery_topic, "flootycompute-nodes-v1"),
        enableRelay = get(config, :enable_relay, true),
        enableMdns = get(config, :enable_mdns, true),
        keyFile = get(config, :key_file, nothing),
        membership_secret = get(config, :membership_secret,
                                get(config, :membershipSecret, nothing)),
        local_api_url = get(config, :local_api_url, get(config, :api_url, nothing)),
        model_names = String[String(m) for m in get(config, :model_names, String[])],
        wrapped = get(config, :wrapped, get(config, :local_provider, nothing)),
    )
end

"""
    add_peer(p::FlootyComputeProvider, ticket::String) -> Bool

Add a peer at runtime from its endpoint ticket. This is the reliable
cross-machine path: mDNS is link-local multicast and is frequently blocked
between hosts, whereas a ticket dial works through relays.
"""
function add_peer(p::FlootyComputeProvider, ticket::String; attempts::Int=3)
    p.nodeRunning || FlootyStreams.start_provider(p)
    # The verify handshake can lose a race with the peer still coming online,
    # so retry a few times before reporting success.
    for i in 1:attempts
        FlootyCompute.addPeer(ticket) == 0 && return true
        i < attempts && sleep(2)
    end
    return false
end
