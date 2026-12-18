"""
    flootycompute/interface.jl

FlootyAbstract provider implementation backed by FlootyCompute (Rust/iroh).

FlootyCompute is a transport. This provider speaks the peer's native inference
shape (OpenAI chat completions) so messages, tools, format, and options survive
the hop. It never assumes the peer is running Ollama.
"""

import FlootyCompute

const PEER_HEALTH_LOCK = ReentrantLock()
# Roles advertised by each peer's models (name -> roles). Filled from
# `flooty_get_peer_models` (the peer Hub's role tags).
const PEER_MODEL_ROLES = Dict{String,Dict{String,Vector{String}}}()
const PEER_CALL_LOCK = ReentrantLock()
const PEER_HEALTH_INFLIGHT_LOCK = ReentrantLock()
const PEER_NODES_CACHE = Ref{Union{Nothing,Dict{String,Any}}}(nothing)
const PEER_NODES_AT = Ref(0.0)
const PEER_HEALTH = Dict{String,Any}()
const PEER_HEALTH_TASKS = Dict{Any, Task}()
const PEER_HEALTH_INTERVAL_S = 10.0
const PEER_FAIL_THRESHOLD = 3
const PEER_MISSING_TTL_S = 30.0
const _PEER_HEALTH_INFLIGHT = Ref(false)

# Run a potentially blocking peer FFI call OFF Julia's main thread (the UI
# pump). If already on a worker thread, run inline; if on thread 1, hand the
# work to a spawned task that yields off thread 1 and wait for it — waiting
# yields the event loop, so the window stays responsive.
function _run_off_main(f::Function)
    Threads.threadid() != 1 && return f()
    task = Threads.@spawn begin
        while Threads.threadid() == 1
            sleep(0.001)
        end
        f()
    end
    return fetch(task)
end

"""
    _spawn_peer_health_refresh!(p)

Async peer-health refresh with dedupe + main-thread guard: the Rust
`getPeerModels` FFI parks for tens of seconds when a peer is unreachable,
and a spawned task can be scheduled onto Julia's main thread (the UI
pump) — blocking there freezes the window. Yield off thread 1 first.
Dedupe uses its OWN lock so a caller (including UI threads) never waits on
PEER_CALL_LOCK while a health FFI call is parked.
"""
function _spawn_peer_health_refresh!(p)
    lock(PEER_HEALTH_INFLIGHT_LOCK) do
        _PEER_HEALTH_INFLIGHT[] && return nothing
        _PEER_HEALTH_INFLIGHT[] = true
    end
    Threads.@spawn try
            while Threads.threadid() == 1
                sleep(0.001)
            end
            _refresh_peer_health_impl!(p)
        catch err
            @debug "[FlootyCompute] peer health refresh failed" exception = err
        finally
            lock(PEER_HEALTH_INFLIGHT_LOCK) do
                _PEER_HEALTH_INFLIGHT[] = false
            end
        end
    return nothing
end

function _peer_health(id::AbstractString)
    return lock(PEER_HEALTH_LOCK) do
        get(PEER_HEALTH, String(id), nothing)
    end
end

function _record_peer_success(id::AbstractString, models::Vector{String})
    lock(PEER_HEALTH_LOCK) do
        PEER_HEALTH[String(id)] = (failures = 0, last_ok = time(),
                                   last_seen = time(), models = models)
    end
    return nothing
end

function _record_peer_failure(id::AbstractString)
    lock(PEER_HEALTH_LOCK) do
        h = get(PEER_HEALTH, String(id), nothing)
        failures = (h === nothing ? 0 : h.failures) + 1
        last_ok = h === nothing ? 0.0 : h.last_ok
        models = h === nothing ? String[] : h.models
        PEER_HEALTH[String(id)] = (failures = failures, last_ok = last_ok,
                                   last_seen = time(), models = models)
    end
    return nothing
end

function _refresh_peer_health!(p::FlootyComputeProvider)
    # Synchronous callers (e.g. _select_peer) may be on the UI/main thread:
    # never park a peer FFI there.
    Threads.threadid() == 1 ||
        return _refresh_peer_health_impl!(p)
    return _run_off_main(() -> _refresh_peer_health_impl!(p))
end

function _refresh_peer_health_impl!(p::FlootyComputeProvider)
    p.nodeRunning || return nothing
    nodes_json = lock(PEER_CALL_LOCK) do
        try
            FlootyCompute.getDiscoveredNodes()
        catch
            ""
        end
    end
    nodes = try
        JSON.parse(nodes_json; dicttype = Dict{String,Any})
    catch
        nothing
    end
    nodes === nothing && return nothing
    PEER_NODES_CACHE[] = nodes
    PEER_NODES_AT[] = time()
    now = time()
    seen = Set{String}()
    for (peer_id, info) in pairs(nodes)
        id = String(peer_id)
        push!(seen, id)
        raw = try
            lock(PEER_CALL_LOCK) do
                FlootyCompute.getPeerModels(id)
            end
        catch err
            @debug "[FlootyCompute] peer health query failed" peer=id exception=err
            _record_peer_failure(id)
            continue
        end
        data = try
            JSON.parse(raw; dicttype = Dict{String,Any})
        catch err
            @debug "[FlootyCompute] peer health parse failed" peer=id exception=err
            _record_peer_failure(id)
            continue
        end
        status = get(data, "status", "success")
        if status != "success" || !haskey(data, "model_names")
            _record_peer_failure(id)
            continue
        end
        models = String[String(m) for m in get(data, "model_names", String[])]
        # Capture per-model roles if the peer advertises them.
        rolesmap = Dict{String,Vector{String}}()
        raw_models = get(data, "models", nothing)
        if raw_models isa AbstractVector
            for m in raw_models
                m isa AbstractDict || continue
                nm = String(get(m, "name", ""))
                isempty(nm) && continue
                rs = String[String(r) for r in get(m, "roles", String[]) if r isa AbstractString]
                isempty(rs) || (rolesmap[nm] = rs)
            end
        end
        lock(PEER_HEALTH_LOCK) do
            PEER_MODEL_ROLES[String(id)] = rolesmap
        end
        _record_peer_success(id, models)
    end
    lock(PEER_HEALTH_LOCK) do
        for id in collect(keys(PEER_HEALTH))
            if !(id in seen) && now - PEER_HEALTH[id].last_seen > PEER_MISSING_TTL_S
                delete!(PEER_HEALTH, id)
            end
        end
    end
    return nothing
end

function _peer_health_loop!(p::FlootyComputeProvider)
    while p.nodeRunning
        sleep(PEER_HEALTH_INTERVAL_S)
        p.nodeRunning || break
        try
            # Route through the deduped, off-main refresh helper: never run
            # the blocking Rust FFI directly on this (main-thread) @async loop.
            _spawn_peer_health_refresh!(p)
        catch err
            @debug "[FlootyCompute] peer health loop failed" exception=err
        end
    end
    return nothing
end

# ─── Lifecycle ─────────────────────────────────────────────────────────

function FlootyStreams.start_provider(p::FlootyComputeProvider)
    p.nodeRunning && return true
    try
        FlootyCompute.initLibrary()
        try
            FlootyCompute.enableTracing()
        catch
        end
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
    if get(PEER_HEALTH_TASKS, p, nothing) === nothing
        PEER_HEALTH_TASKS[p] = @async _peer_health_loop!(p)
    end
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
    delete!(PEER_HEALTH_TASKS, p)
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
        return JSON.parse(f(); dicttype = Dict{String,Any})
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
    nodes = PEER_NODES_CACHE[]
    if nodes === nothing
        # NEVER refresh synchronously here: callers include UI/main-thread
        # paths, and the Rust discovery FFI parks for tens of seconds when
        # a peer is unreachable (measured main-thread freeze). Refresh
        # async instead; empty until the first refresh lands.
        _spawn_peer_health_refresh!(p)
        return NamedTuple[]
    end
    peers = NamedTuple[]
    now = time()
    for (peer_id, info) in pairs(nodes)
        id = String(peer_id)
        health = _peer_health(id)
        if health !== nothing
            health.failures >= PEER_FAIL_THRESHOLD && continue
            now - health.last_seen > PEER_MISSING_TTL_S && continue
            models = health.models
        else
            models = try
                get(info, "model_names", String[])
            catch
                String[]
            end
        end
        push!(peers, (peer_id=id, models=String[String(m) for m in models]))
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
        # The picker can show a just-joined peer before the health loop has
        # refreshed its cache. Refresh once before declaring the peer absent.
        try
            _refresh_peer_health!(p)
        catch
        end
        for peer in discover_peers(p)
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
    args_json = args isa AbstractString ? String(args) : JSON.json(args)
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
        # Streaming requests are relayed frame-by-frame over iroh; non-streaming
        # requests are a single request/response round-trip.
        "stream" => stream,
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

function _try_parse_json_object(text::AbstractString)
    s = strip(String(text))
    isempty(s) && return nothing
    try
        return JSON.parse(s; dicttype = Dict{String,Any})
    catch
    end
    i = firstindex(s)
    while true
        start = findnext('{', s, i)
        start === nothing && return nothing
        depth = 0
        in_str = false
        escaped = false
        for j in start:lastindex(s)
            c = s[j]
            if in_str
                if escaped
                    escaped = false
                elseif c == '\\'
                    escaped = true
                elseif c == '"'
                    in_str = false
                end
            elseif c == '"'
                in_str = true
            elseif c == '{'
                depth += 1
            elseif c == '}'
                depth -= 1
                if depth == 0
                    candidate = String(s[start:j])
                    try
                        return JSON.parse(candidate; dicttype = Dict{String,Any})
                    catch
                    end
                    i = nextind(s, j)
                    break
                end
            end
        end
        depth > 0 && return nothing
    end
end

function _parse_inference_json(text::AbstractString)
    stripped = strip(String(text))
    if startswith(stripped, "data:") || occursin("\ndata:", stripped)
        objs = Any[]
        for line in split(stripped, '\n')
            line = strip(line)
            startswith(line, "data:") || continue
            payload = strip(line[6:end])
            (payload == "[DONE]" || isempty(payload)) && continue
            obj = _try_parse_json_object(payload)
            obj === nothing || push!(objs, obj)
        end
        isempty(objs) || return last(objs)
    end
    return _try_parse_json_object(stripped)
end

function _parse_inference_response(raw::AbstractString)
    text = strip(String(raw))
    startswith(text, "Error: ") && return _error_response(strip(text[8:end]))
    data = _parse_inference_json(text)
    if data === nothing
        @warn "FlootyCompute peer returned non-JSON response" raw = first(text, 600)
        return _error_response("FlootyCompute peer returned an unreadable response")
    end

    status = get(data, "status", nothing)
    if status !== nothing && String(status) == "error"
        return _error_response(String(get(data, "message", "unknown peer error")))
    end

    if haskey(data, "error")
        err = data["error"]
        message = err isa AbstractDict ? get(err, "message", "unknown peer error") : String(err)
        return _error_response(String(message))
    end

    # OpenAI chat completions: {"choices":[{"message":{...}}]}
    choices = get(data, "choices", nothing)
    if choices !== nothing && !isempty(choices)
        choice = choices[1]
        msg = get(choice, "message", nothing)
        msg === nothing && return _error_response("peer returned no message")
        content = get(msg, "content", nothing)
        thinking = get(msg, "reasoning_content", get(msg, "reasoning", get(msg, "thinking", nothing)))
        calls = _ollama_tool_calls(get(msg, "tool_calls", nothing))
        usage = get(data, "usage", nothing)
        return ChatResponse(
            OllamaMessage(
                role=String(get(msg, "role", "assistant")),
                content=content === nothing ? "" : String(content),
                thinking=thinking === nothing ? nothing : String(thinking),
                tool_calls=calls,
            ),
            get(data, "model", nothing),
            nothing, true, nothing, nothing,
            usage === nothing ? nothing : get(usage, "prompt_tokens", nothing),
            usage === nothing ? nothing : get(usage, "completion_tokens", nothing),
            nothing,
        )
    end

    # Ollama chat: {"message":{"content":...}}
    msg = get(data, "message", nothing)
    if msg isa AbstractDict
        calls = _ollama_tool_calls(get(msg, "tool_calls", nothing))
        thinking = get(msg, "thinking", nothing)
        return ChatResponse(
            OllamaMessage(
                role=String(get(msg, "role", "assistant")),
                content=String(get(msg, "content", "")),
                thinking=thinking === nothing ? nothing : String(thinking),
                tool_calls=calls,
            ),
            get(data, "model", nothing),
            nothing, true, nothing, nothing,
            get(data, "prompt_eval_count", nothing),
            get(data, "eval_count", nothing),
            nothing,
        )
    end

    content = get(data, "content", nothing)
    content === nothing && (content = get(data, "response", text))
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
        peer_id, _ = _split_peer_model(model)
        if peer_id !== nothing
            deadline = time() + 20.0
            while peer === nothing && time() < deadline
                sleep(1.0)
                peer, remote_model = _select_peer(p, model)
            end
        end
    end
    if peer === nothing
        resp = _error_response("No FlootyCompute peer available for model $model")
        return stream ? _single_chunk(resp) : resp
    end

    payload = _openai_payload(remote_model, messages;
                              stream = stream, format = format, options = options,
                              tools = tools)
    payload_json = JSON.json(payload; omit_null = true)

    if stream
        # The producer blocks on the P2P frame reader (a gc-safe ccall), so it
        # must run on a SEPARATE thread from the consumer that iterates this
        # channel — otherwise the blocked ccall would starve the consumer task.
        ch = Channel{ChatResponse}(1024)
        Threads.@spawn begin
            try
                while Threads.threadid() == 1
                    sleep(0.001)
                end
                _produce_compute_stream!(ch, peer, remote_model, payload_json)
            finally
                close(ch)
            end
        end
        return ch
    end

    raw = try
        _run_off_main(() -> lock(PEER_CALL_LOCK) do
            FlootyCompute.sendInferenceJson(peer.peer_id, payload_json)
        end)
    catch e
        resp = _error_response("FlootyCompute request failed: $e")
        return resp
    end
    return _parse_inference_response(raw)
end

function _single_chunk(resp::ChatResponse)
    return Channel{ChatResponse}(1) do ch
        put!(ch, resp)
    end
end

# ─── Streaming chat over the P2P transport ─────────────────────────────
# The peer relays its local Hub response body (OpenAI SSE or Ollama NDJSON) as
# raw byte chunks over iroh. We parse complete lines as they arrive and emit one
# ChatResponse per content/thinking delta, so the UI renders tokens live.

mutable struct _StreamToolAcc
    names::Dict{Int,String}
    args::Dict{Int,String}
    ids::Dict{Int,String}
end
_StreamToolAcc() =
    _StreamToolAcc(Dict{Int,String}(), Dict{Int,String}(), Dict{Int,String}())

function _apply_tool_deltas!(acc::_StreamToolAcc, tcs)
    tcs isa AbstractVector || return nothing
    for tc in tcs
        tc isa AbstractDict || continue
        idx = Int(get(tc, "index", 0))
        fn = get(tc, "function", nothing)
        if fn isa AbstractDict
            nm = get(fn, "name", nothing)
            nm isa AbstractString && !isempty(nm) &&
                (acc.names[idx] = get(acc.names, idx, "") * String(nm))
            ar = get(fn, "arguments", nothing)
            ar isa AbstractString &&
                (acc.args[idx] = get(acc.args, idx, "") * String(ar))
        end
        id = get(tc, "id", nothing)
        id isa AbstractString && !isempty(id) && (acc.ids[idx] = String(id))
    end
    return nothing
end

function _tools_from_acc(acc::_StreamToolAcc)
    isempty(acc.names) && isempty(acc.args) && return nothing
    calls = OllamaToolCall[]
    for idx in sort!(collect(union(keys(acc.names), keys(acc.args))))
        name = get(acc.names, idx, "")
        args_str = get(acc.args, idx, "")
        args = if isempty(strip(args_str))
            Dict{String,Any}()
        else
            try
                JSON.parse(args_str; dicttype = Dict{String,Any})
            catch
                Dict{String,Any}()
            end
        end
        push!(calls, OllamaToolCall(OllamaToolCallFunction(name, args),
                                    get(acc.ids, idx, nothing)))
    end
    return isempty(calls) ? nothing : calls
end

# One streamed line -> (:done, "") | (:error, msg) | (:delta, (content, think))
# | nothing (ignore / incomplete).
function _parse_stream_line(line::AbstractString, acc::_StreamToolAcc)
    s = strip(line)
    isempty(s) && return nothing
    if startswith(s, "data:")
        s = strip(s[6:end])
        isempty(s) && return nothing
        s == "[DONE]" && return (:done, "")
    elseif startswith(s, "event:") || startswith(s, "id:") || startswith(s, ":")
        return nothing
    end
    obj = try
        JSON.parse(s; dicttype = Dict{String,Any})
    catch
        return nothing
    end
    obj isa AbstractDict || return nothing
    if haskey(obj, "error")
        e = obj["error"]
        msg = e isa AbstractDict ? String(get(e, "message", "error")) : String(e)
        return (:error, msg)
    end
    content = ""
    thinking = ""
    choices = get(obj, "choices", nothing)
    if choices isa AbstractVector && !isempty(choices)
        ch = choices[1]
        ch isa AbstractDict || return nothing
        src = get(ch, "delta", nothing)
        src === nothing && (src = get(ch, "message", nothing))
        if src isa AbstractDict
            c = get(src, "content", nothing)
            c isa AbstractString && (content *= String(c))
            for f in ("reasoning", "reasoning_content", "thinking")
                v = get(src, f, nothing)
                v isa AbstractString && !isempty(v) && (thinking *= String(v))
            end
            _apply_tool_deltas!(acc, get(src, "tool_calls", nothing))
        end
    else
        msg = get(obj, "message", nothing)
        if msg isa AbstractDict
            c = get(msg, "content", nothing)
            c isa AbstractString && (content *= String(c))
            t = get(msg, "thinking", nothing)
            t isa AbstractString && (thinking *= String(t))
            _apply_tool_deltas!(acc, get(msg, "tool_calls", nothing))
        elseif haskey(obj, "response")
            r = obj["response"]
            r isa AbstractString && (content *= String(r))
        end
    end
    (isempty(content) && isempty(thinking)) && return nothing
    return (:delta, (content, thinking))
end

function _produce_compute_stream!(ch::Channel{ChatResponse}, peer, model,
                                  payload_json::AbstractString)
    handle = try
        FlootyCompute.startInferenceStream(peer.peer_id, payload_json)
    catch e
        put!(ch, _error_response("FlootyCompute stream start failed: " *
                                 sprint(showerror, e)))
        return nothing
    end
    if handle == C_NULL
        put!(ch, _error_response("FlootyCompute streaming unavailable for this peer"))
        return nothing
    end
    acc = _StreamToolAcc()
    pending = ""
    done = false
    try
        while !done
            bytes = FlootyCompute.streamNext(handle)
            isempty(bytes) && break
            pending *= String(bytes)
            parts = split(pending, '\n')
            pending = String(parts[end])
            for line in @view parts[1:end-1]
                r = _parse_stream_line(line, acc)
                r === nothing && continue
                kind, val = r
                if kind === :done
                    done = true
                    break
                elseif kind === :error
                    put!(ch, _error_response(val))
                    done = true
                    break
                else
                    content, think = val
                    put!(ch, ChatResponse(
                        OllamaMessage(role = "assistant",
                                      content = isempty(content) ? nothing : content,
                                      thinking = isempty(think) ? nothing : think),
                        String(model), "", false,
                        nothing, nothing, nothing, nothing, nothing))
                end
            end
        end
        put!(ch, ChatResponse(
            OllamaMessage(role = "assistant", content = "",
                          tool_calls = _tools_from_acc(acc)),
            String(model), "", true,
            nothing, nothing, nothing, nothing, nothing))
    catch e
        put!(ch, _error_response("FlootyCompute stream failed: " *
                                 sprint(showerror, e)))
    finally
        FlootyCompute.freeInferenceStream(handle)
    end
    return nothing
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
        ok = _run_off_main(() -> lock(PEER_CALL_LOCK) do
            FlootyCompute.addPeer(ticket) == 0
        end)
        ok && return true
        i < attempts && sleep(2)
    end
    return false
end

# ─── SystemOne (decision) over P2P ──────────────────────────────────────────
# Forward the typed decision request to the peer Hub's /v1/systemone through the
# same P2P inference round-trip, using the `__path` hint the peer honours.
function FlootyStreams.systemone(p::FlootyComputeProvider, model::String, state, questions;
                                 images = nothing, keep_alive = nothing)
    p.nodeRunning || FlootyStreams.start_provider(p)
    peer, remote_model = _select_peer(p, model)
    if peer === nothing
        peer_id, _ = _split_peer_model(model)
        if peer_id !== nothing
            deadline = time() + 20.0
            while peer === nothing && time() < deadline
                sleep(1.0)
                peer, remote_model = _select_peer(p, model)
            end
        end
    end
    peer === nothing && error("No FlootyCompute peer available for model $model")
    req = SystemOneRequest(; model = remote_model, state = state,
                           questions = questions, images = images,
                           keep_alive = keep_alive)
    payload = JSON.parse(JSON.json(req; omit_null = true);
                         dicttype = Dict{String,Any})
    payload["__path"] = "/v1/systemone"
    raw = try
        _run_off_main(() -> lock(PEER_CALL_LOCK) do
            FlootyCompute.sendInferenceJson(peer.peer_id, JSON.json(payload))
        end)
    catch err
        error("FlootyCompute systemone failed: $err")
    end
    return _parse_systemone_response(JSON.parse(raw; dicttype = Dict{String,Any}))
end

# Raw systemone over P2P: forward the request dict to the peer's /v1/systemone.
function FlootyStreams.systemone_raw(p::FlootyComputeProvider, model::String,
                                     payload::AbstractDict)
    p.nodeRunning || FlootyStreams.start_provider(p)
    peer, remote_model = _select_peer(p, model)
    if peer === nothing
        peer_id, _ = _split_peer_model(model)
        if peer_id !== nothing
            deadline = time() + 20.0
            while peer === nothing && time() < deadline
                sleep(1.0)
                peer, remote_model = _select_peer(p, model)
            end
        end
    end
    peer === nothing && error("No FlootyCompute peer available for model $model")
    body = Dict{String,Any}(payload)
    body["model"] = remote_model
    body["__path"] = "/v1/systemone"
    raw = _run_off_main(() -> lock(PEER_CALL_LOCK) do
        FlootyCompute.sendInferenceJson(peer.peer_id, JSON.json(body))
    end)
    return JSON.parse(raw; dicttype = Dict{String,Any})
end

"""Roles a peer advertised for its models (name -> roles); empty when untagged."""
function FlootyStreams.peer_model_roles(peer_id::AbstractString)
    lock(PEER_HEALTH_LOCK) do
        get(PEER_MODEL_ROLES, String(peer_id), Dict{String,Vector{String}}())
    end
end

"""Announce this node's models WITH roles: `entries` is a vector of
`(name, roles)` pairings (Dicts or NamedTuples). Backward compatible."""
function FlootyStreams.announce_models!(p::FlootyComputeProvider, entries)
    p.nodeRunning || return false
    try
        FlootyCompute.announceModelsJson(JSON.json(entries))
        return true
    catch err
        @debug "[FlootyCompute] announce_models! failed" exception = err
        return false
    end
end
