using FlootyAbstract
using FlootyBase: ToolParameter
using OrderedCollections
using JSON

# Build OpenAITool from AbstractTool using FlootySessions interface
function FlootyAbstract.build_tool(tool::AbstractTool, provider::OpenAIProvider)
    # Use FlootyAbstract interface to get tool info
    name = FlootyAbstract.tool_name(tool)
    desc = FlootyAbstract.tool_description(tool)
    params = FlootyAbstract.tool_parameters(tool)
    
    # params should be Vector{ToolParameter}
    parameters = openai_tool_parameters_to_dict(params)
    
    OpenAITool(
        "function",
        OpenAIFunction(name, desc, parameters)
    )
end

# Convert ToolParameter vector to OpenAI API format (OrderedDict)
function openai_tool_parameters_to_dict(params::Vector{ToolParameter})
    properties = OrderedDict{String,Any}()
    required = String[]
    
    for param in params
        properties[param.name] = OrderedDict{String,Any}(
            "type" => param.param_type,
            "description" => param.description
        )
        if param.required
            push!(required, param.name)
        end
    end
    
    OrderedDict{String,Any}(
        "type" => "object",
        "properties" => properties,
        "required" => required
    )
end

# Also accept OrderedDict for OpenAI (which already stores params as OrderedDict)
function openai_tool_parameters_to_dict(params::OrderedDict{String,Any})
    params
end


function StructUtils.lift(::Type{OpenAIFunction}, x::OrderedDict{String,Any})
    name = get(x, "name", "")
    if haskey(x, "arguments")
        args_str = x["arguments"]
        args_dict = try JSON.parse(args_str; dicttype = OrderedDict{String,Any}) catch _ OrderedDict{String,Any}() end
        return OpenAIFunction(name, nothing, args_dict, args_str)
    else
        params_dict = get(x, "parameters", OrderedDict{String,Any}())
        props = get(params_dict, "properties", OrderedDict{String,Any}())
        req_list = get(params_dict, "required", String[])
        
        params = ToolParameter[]
        for (n, info) in props
            push!(params, ToolParameter(
                n,
                get(info, "type", "string"),
                get(info, "description", ""),
                required = n in req_list
            ))
        end
        
        parameters = OrderedDict{String,Any}(
            "type" => "object",
            "properties" => props,
            "required" => req_list
        )
        
        return OpenAIFunction(name, get(x, "description", nothing), parameters, nothing)
    end
end

# ── raw tool-call payload parsing ──────────────────────────────────────────
# Model backends emit raw channel payloads (FlootyLlamaCpp hands them up with
# no protocol knowledge). This is the protocol layer: turn one raw payload
# into an OpenAI-shaped tool call.

function _tool_arg_value(raw::AbstractString)
    text = strip(raw)
    # MiniCPM wraps values containing shell operators in XML CDATA sections.
    # The client must receive the command, not the XML wrapper.
    cdata = match(r"^<!\[CDATA\[(.*?)\]\]>$"s, text)
    cdata === nothing || (text = String(cdata.captures[1]))
    isempty(text) && return ""
    structured = any(p -> startswith(text, p), ("{", "[", "\"")) ||
                 text in ("true", "false", "null") || occursin(r"^-?[0-9]", text)
    structured || return text
    return try
        JSON.parse(text; dicttype = Dict{String,Any})
    catch
        text
    end
end

"""
    parse_tool_block(block; id=nothing) -> Dict{String,Any}

Parse one raw tool-call block into an OpenAI `tool_calls` entry. Supports
Qwen's XML-ish `<function=name><parameter=key>value</parameter>` form, a JSON
object, and the compact `[name(key='value', ...)]` form.
"""
function parse_tool_block(block::AbstractString; id::Union{Nothing,AbstractString}=nothing)
    text = strip(String(block))
    isempty(text) && return nothing

    name = ""
    args = Dict{String,Any}()

    # MiniCPM: <function name="x"><parameter name="k">v</parameter></function>
    m = match(r"<function\s+name=[\"']([^\"']+)[\"']\s*>", text)
    if m !== nothing
        name = String(m.captures[1])
        for pm in eachmatch(r"<param(?:eter)?\s+name=[\"']([^\"']+)[\"']\s*>(.*?)</param(?:eter)?>"s, text)
            args[String(pm.captures[1])] = _tool_arg_value(String(pm.captures[2]))
        end
    else
        m = match(Regex("<" * "function=([^>\\n]+)" * ">"), text)
        if m !== nothing
            name = String(m.captures[1])
            for pm in eachmatch(Regex("<" * "parameter=([^>\\n]+)" * ">\\s*(.*?)\\s*</parameter>", "s"), text)
                args[String(pm.captures[1])] = _tool_arg_value(String(pm.captures[2]))
            end
        elseif startswith(text, "[") && endswith(text, "]")
            inner = strip(text[2:end-1])
            call = match(r"^([A-Za-z_][A-Za-z0-9_]*)\((.*)\)$"s, inner)
            if call !== nothing
                name = String(call.captures[1])
                body = String(call.captures[2])
                for pm in eachmatch(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:'([^']*)'|\"([^\"]*)\"|([^,\s]+))", body)
                    key = String(pm.captures[1])
                    val = something(pm.captures[2], pm.captures[3], pm.captures[4], "")
                    args[key] = _tool_arg_value(String(val))
                end
            end
        else
            parsed = try
                JSON.parse(text; dicttype = Dict{String,Any})
            catch
                nothing
            end
            if parsed isa AbstractDict
                fn = get(parsed, "function", parsed)
                name = String(get(fn, "name", ""))
                a = get(fn, "arguments", Dict{String,Any}())
                args = a isa AbstractDict ?
                    Dict{String,Any}(String(k) => v for (k, v) in pairs(a)) :
                    Dict{String,Any}()
                id === nothing && (id = get(parsed, "id", nothing))
            end
        end
    end

    isempty(name) && return nothing
    return Dict{String,Any}(
        "id" => something(id, "call_" * string(time_ns())),
        "type" => "function",
        "function" => Dict{String,Any}(
            "name" => name,
            "arguments" => JSON.json(args),
        ),
    )
end
