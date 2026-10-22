import { describe, expect, test, vi } from "vitest"

// Mock only streamText, keep the real tool/jsonSchema exports
vi.mock("ai", async (importOriginal) => {
	const actual = await importOriginal<typeof import("ai")>()
	return {
		...actual,
		streamText: vi.fn(),
	}
})

import type { OpenAIOAuthProvider } from "@openai-oauth/ai-sdk"
import { APICallError, RetryError, streamText } from "ai"
import { streamChatCompletions } from "../src/chat-stream.js"
import type { ChatRequest } from "../src/types.js"

const mockedStreamText = vi.mocked(streamText)

type StreamTextResult = ReturnType<typeof streamText>
type ToolCallChunk = {
	choices?: Array<{
		delta?: {
			tool_calls?: Array<{
				function?: {
					arguments?: string
				}
			}>
		}
	}>
}

/** Helper to create a fake fullStream async iterable from an array of parts. */
function fakeFullStream(parts: unknown[]): StreamTextResult {
	return {
		fullStream: (async function* () {
			for (const part of parts) {
				yield part
			}
		})(),
	} as unknown as StreamTextResult
}

/** Parse all SSE data lines from a streaming response. */
async function collectSseData(response: Response): Promise<unknown[]> {
	const text = await response.text()
	return text
		.split("\n")
		.filter((line) => line.startsWith("data: "))
		.map((line) => line.slice(6))
		.filter((data) => data !== "[DONE]")
		.map((data) => JSON.parse(data))
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
	typeof value === "object" && value !== null

const isToolCallChunk = (chunk: unknown): chunk is ToolCallChunk => {
	if (!isRecord(chunk) || !Array.isArray(chunk.choices)) {
		return false
	}
	const firstChoice = chunk.choices[0]
	if (!isRecord(firstChoice) || !isRecord(firstChoice.delta)) {
		return false
	}
	return Array.isArray(firstChoice.delta.tool_calls)
}

const getToolCallArguments = (chunk: ToolCallChunk): string =>
	chunk.choices?.[0]?.delta?.tool_calls?.[0]?.function?.arguments ?? ""

/** Find SSE chunks that contain tool_calls in the delta. */
function findToolCallChunks(chunks: unknown[]): ToolCallChunk[] {
	return chunks.filter(isToolCallChunk)
}

const dummyProvider = (() => ({})) as unknown as OpenAIOAuthProvider
const dummyLogContext = {
	requestId: "test-req",
	startedAt: Date.now(),
}
const usage = {
	inputTokens: 10,
	outputTokens: 20,
	totalTokens: 30,
	reasoningTokens: 4,
	cachedInputTokens: 3,
}

const usageLimitError = () =>
	new RetryError({
		message:
			"Failed after 3 attempts. Last error: The usage limit has been reached",
		reason: "maxRetriesExceeded",
		errors: [
			new APICallError({
				message: "The usage limit has been reached",
				url: "https://chatgpt.com/backend-api/codex/responses",
				requestBodyValues: {},
				statusCode: 429,
				responseBody:
					'{"error":{"type":"usage_limit_reached","message":"The usage limit has been reached","resets_in_seconds":5220}}',
				data: {
					error: {
						type: "usage_limit_reached",
						message: "The usage limit has been reached",
						resets_in_seconds: 5220,
					},
				},
				isRetryable: true,
			}),
		],
	})

const textRequest: ChatRequest = {
	model: "gpt-5.4",
	messages: [{ role: "user", content: "hi" }],
}

describe("streamChatCompletions", () => {
	test("emits tool call arguments from deltas when model streams them", async () => {
		mockedStreamText.mockReturnValue(
			fakeFullStream([
				{
					type: "tool-input-start",
					id: "call_1",
					toolName: "Read",
				},
				{
					type: "tool-input-delta",
					id: "call_1",
					delta: '{"file',
				},
				{
					type: "tool-input-delta",
					id: "call_1",
					delta: '_path":"/etc/hosts"}',
				},
				// tool-call also fires but should be skipped since deltas were emitted
				{
					type: "tool-call",
					toolCallId: "call_1",
					toolName: "Read",
					input: { file_path: "/etc/hosts" },
				},
				{
					type: "finish",
					finishReason: "tool-calls",
					totalUsage: usage,
				},
			]),
		)

		const request: ChatRequest = {
			model: "gpt-5.4",
			messages: [{ role: "user", content: "read /etc/hosts" }],
			tools: [
				{
					type: "function",
					function: {
						name: "Read",
						parameters: {
							type: "object",
							properties: { file_path: { type: "string" } },
						},
					},
				},
			],
		}

		const response = await streamChatCompletions(
			request,
			dummyProvider,
			dummyLogContext,
		)

		expect(response.status).toBe(200)

		const chunks = await collectSseData(response)
		const toolChunks = findToolCallChunks(chunks)

		// Should have 3 tool call chunks: start + 2 deltas (tool-call skipped)
		expect(toolChunks).toHaveLength(3)

		// First chunk: tool-input-start with name and empty arguments
		expect(toolChunks[0]).toMatchObject({
			choices: [
				{
					delta: {
						tool_calls: [
							{
								id: "call_1",
								type: "function",
								function: { name: "Read", arguments: "" },
							},
						],
					},
				},
			],
		})

		// Remaining chunks: deltas with argument fragments
		const args = toolChunks
			.slice(1)
			.map((chunk) => getToolCallArguments(chunk))
			.join("")

		expect(args).toBe('{"file_path":"/etc/hosts"}')
		expect(chunks).toContainEqual(
			expect.objectContaining({
				choices: [
					expect.objectContaining({
						finish_reason: "tool_calls",
					}),
				],
			}),
		)
		expect(chunks).toContainEqual(
			expect.objectContaining({
				choices: [],
				usage: {
					prompt_tokens: 10,
					completion_tokens: 20,
					total_tokens: 30,
					prompt_tokens_details: {
						cached_tokens: 3,
					},
					completion_tokens_details: {
						reasoning_tokens: 4,
					},
				},
			}),
		)
	})

	test("emits tool call arguments from tool-call event when model skips deltas", async () => {
		// Simulates gpt-5.3-codex-spark behavior: no tool-input-delta events
		mockedStreamText.mockReturnValue(
			fakeFullStream([
				{
					type: "tool-input-start",
					id: "call_2",
					toolName: "Read",
				},
				// No tool-input-delta — model returns args in one shot
				{
					type: "tool-call",
					toolCallId: "call_2",
					toolName: "Read",
					input: { file_path: "/etc/hosts", offset: 0, limit: 1000 },
				},
				{
					type: "finish",
					finishReason: "tool-calls",
					totalUsage: usage,
				},
			]),
		)

		const request: ChatRequest = {
			model: "gpt-5.3-codex-spark",
			messages: [{ role: "user", content: "read /etc/hosts" }],
			tools: [
				{
					type: "function",
					function: {
						name: "Read",
						parameters: {
							type: "object",
							properties: {
								file_path: { type: "string" },
								offset: { type: "integer" },
								limit: { type: "integer" },
							},
						},
					},
				},
			],
		}

		const response = await streamChatCompletions(
			request,
			dummyProvider,
			dummyLogContext,
		)

		expect(response.status).toBe(200)

		const chunks = await collectSseData(response)
		const toolChunks = findToolCallChunks(chunks)

		// Should have 2 tool call chunks: start + complete args from tool-call
		expect(toolChunks).toHaveLength(2)

		// First chunk: tool-input-start
		expect(toolChunks[0]).toMatchObject({
			choices: [
				{
					delta: {
						tool_calls: [
							{
								id: "call_2",
								function: { name: "Read", arguments: "" },
							},
						],
					},
				},
			],
		})

		// Second chunk: complete arguments from tool-call fallback
		const args = getToolCallArguments(toolChunks[1] ?? {})
		expect(JSON.parse(args)).toEqual({
			file_path: "/etc/hosts",
			offset: 0,
			limit: 1000,
		})
	})

	test("returns upstream error status when stream fails before any output", async () => {
		mockedStreamText.mockReturnValue(
			fakeFullStream([
				{ type: "start" },
				{ type: "error", error: usageLimitError() },
			]),
		)

		const response = await streamChatCompletions(
			textRequest,
			dummyProvider,
			dummyLogContext,
		)

		expect(response.status).toBe(429)
		expect(response.headers.get("content-type")).toContain("application/json")
		expect(await response.json()).toEqual({
			error: {
				type: "usage_limit_reached",
				message: "The usage limit has been reached",
				resets_in_seconds: 5220,
			},
		})
	})

	test("returns server error when stream fails before any output with unstructured error", async () => {
		mockedStreamText.mockReturnValue(
			fakeFullStream([
				{ type: "start" },
				{ type: "error", error: new Error("socket hang up") },
			]),
		)

		const response = await streamChatCompletions(
			textRequest,
			dummyProvider,
			dummyLogContext,
		)

		expect(response.status).toBe(500)
		expect(await response.json()).toEqual({
			error: {
				type: "server_error",
				message: "socket hang up",
			},
		})
	})

	test("reports error in-band when stream fails after output", async () => {
		mockedStreamText.mockReturnValue(
			fakeFullStream([
				{ type: "start" },
				{ type: "start-step" },
				{ type: "text-delta", id: "txt_1", text: "Hel" },
				{ type: "error", error: usageLimitError() },
			]),
		)

		const response = await streamChatCompletions(
			textRequest,
			dummyProvider,
			dummyLogContext,
		)

		expect(response.status).toBe(200)

		const text = await response.text()
		expect(text).not.toContain("[DONE]")

		const chunks = text
			.split("\n")
			.filter((line) => line.startsWith("data: "))
			.map((line) => JSON.parse(line.slice(6)))
		expect(chunks).toContainEqual(
			expect.objectContaining({
				choices: [expect.objectContaining({ delta: { content: "Hel" } })],
			}),
		)
		expect(chunks.at(-1)).toEqual({
			error: {
				type: "usage_limit_reached",
				message: "The usage limit has been reached",
				resets_in_seconds: 5220,
			},
		})
		expect(chunks).not.toContainEqual(
			expect.objectContaining({
				choices: [expect.objectContaining({ finish_reason: "stop" })],
			}),
		)
	})
})
