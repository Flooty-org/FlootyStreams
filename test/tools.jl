using Test
using FlootyStreams
using FlootyAbstract: AbstractTool, tool_name, tool_description, tool_parameters,
                     call_name, call_arguments, build_tool
using FlootyBase: pwd_tool, ls_tool, read_tool, write_tool
using JSON3

test_dir = mktempdir()
test_file = joinpath(test_dir, "sample.md")
write(test_file, "# Sample\n\nline 2\nline 3\n")

param(tool, name) = only(filter(p -> p.name == name, tool_parameters(tool)))

@testset "Tool Definitions" begin
    @testset "pwd_tool" begin
        tool = pwd_tool()
        @test tool isa AbstractTool
        @test tool_name(tool) == "pwd"
        @test isempty(tool_parameters(tool))
    end

    @testset "ls_tool" begin
        tool = ls_tool()
        @test tool_name(tool) == "ls"
        path = param(tool, "path")
        @test path.param_type == "string"
        @test !path.required
        @test path.default == "."
    end

    @testset "read_tool" begin
        tool = read_tool()
        @test tool_name(tool) == "read"
        @test param(tool, "path").required
        @test !param(tool, "start_line").required
        @test !param(tool, "end_line").required
    end

    @testset "write_tool" begin
        tool = write_tool()
        @test tool_name(tool) == "write"
        @test param(tool, "path").required
        @test param(tool, "content").required
        @test !param(tool, "start_line").required
        @test !param(tool, "end_line").required
    end
end

@testset "Tool JSON Serialization" begin
    provider = FlootyStreams.OllamaProvider()
    tools = [pwd_tool(), ls_tool(), read_tool(), write_tool()]

    for tool in tools
        json = JSON3.write(build_tool(tool, provider))
        @test json isa String
        @test occursin("\"type\":\"function\"", json)
        @test occursin("\"function\":{", json)
    end
end

@testset "Simulated Tool Call Parsing" begin
    @testset "pwd call" begin
        call_json = """{"function": {"name": "pwd", "arguments": {}}}"""
        call = JSON3.read(call_json, FlootyStreams.OllamaToolCall)
        @test call_name(call) == "pwd"
        @test isempty(call_arguments(call))
    end

    @testset "read call with line range" begin
        call_json = """{"function": {"name": "read", "arguments": {"path": "$(test_file)", "start_line": 3, "end_line": 5}}}"""
        call = JSON3.read(call_json, FlootyStreams.OllamaToolCall)
        @test call_name(call) == "read"
        @test call_arguments(call)["path"] == test_file
        @test call_arguments(call)["start_line"] == 3
        @test call_arguments(call)["end_line"] == 5
    end

    @testset "write call with line range" begin
        call_json = """{"function": {"name": "write", "arguments": {"path": "file.txt", "content": "new content", "start_line": 10, "end_line": 15}}}"""
        call = JSON3.read(call_json, FlootyStreams.OllamaToolCall)
        @test call_name(call) == "write"
        args = call_arguments(call)
        @test args["path"] == "file.txt"
        @test args["content"] == "new content"
        @test args["start_line"] == 10
        @test args["end_line"] == 15
    end

    @testset "ls call" begin
        call_json = """{"function": {"name": "ls", "arguments": {"path": "/home/user"}}}"""
        call = JSON3.read(call_json, FlootyStreams.OllamaToolCall)
        @test call_name(call) == "ls"
        @test call_arguments(call)["path"] == "/home/user"
    end
end

@testset "ChatRequest with Tools" begin
    provider = FlootyStreams.OllamaProvider()
    msg = FlootyStreams.OllamaMessage(role="user", content="Check what files are here")
    tools = [build_tool(t, provider) for t in (pwd_tool(), ls_tool(), read_tool())]

    request = FlootyStreams.ChatRequest(
        model="nemotron-3-nano:30b-cloud",
        messages=[msg],
        stream=false,
        tools=tools
    )

    json = JSON3.write(request)
    @test occursin("\"tools\":[", json)
    @test occursin("\"type\":\"function\"", json)
end

rm(test_dir, recursive=true)
