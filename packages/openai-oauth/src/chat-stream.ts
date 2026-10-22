import type { OpenAIOAuthProvider } from "@openai-oauth/ai-sdk"
import { APICallError, RetryError, streamText } from "ai"
import {
	createToolSet,
	toModelMessages,
	toToolChoice,
} from "./chat-messages.js"
import { emitRequestLog } from "./logging.js"
import {
	isRecord,
	mapFinishReason,
	sseHeaders,
	toJsonResponse,
	toUsage,
} from "./shared.js"
import type {
	ChatRequest,
	OpenAIOAuthServerLogEvent,
	UsageLike,
} from "./types.js"

const encodeSse = (data: unknown): Uint8Array =>
	new TextEncoder().encode(`data: ${JSON.stringify(data)}\n\n`)

const encodeDone = (): Uint8Array =>
	new TextEncoder().encode("data: [DONE]\n\n")

type ChatStreamError = {
	status: number
	body: { error: Record<string, unknown> }
}

const toChatStreamError = (error: unknown): ChatStreamError => {
	const cause = RetryError.isInstance(error) ? error.lastError : error
	if (
		APICallError.isInstance(cause) &&
		cause.statusCode !== undefined &&
		cause.statusCode >= 400 &&
		cause.statusCode <= 599
	) {
		// Preserve the upstream error object (e.g. usage_limit_reached), so
		// clients can tell why the request failed.
		const upstream =
			isRecord(cause.data) && isRecord(cause.data.error) ? cause.data.error : {}
		return {
			status: cause.statusCode,
			body: {
				error: {
					type: "upstream_error",
					...upstream,
					message:
						typeof upstream.message === "string"
							? upstream.message
							: cause.message,
				},
			},
		}
	}
	return {
		status: 500,
		body: {
			error: {
				type: "server_error",
				message:
					cause instanceof Error
						? cause.message
						: "Streaming chat completion failed.",
			},
		},
	}
}

const logChatStreamError = (
	logger: ((event: OpenAIOAuthServerLogEvent) => void) | undefined,
	requestId: string,
	startedAt: number,
	error: unknown,
) => {
	emitRequestLog(logger, {
		type: "chat_error",
		requestId,
		path: "/v1/chat/completions",
		durationMs: Date.now() - startedAt,
		message:
			error instanceof Error
				? error.message
				: "Streaming chat completion failed.",
	})
}

const logChatStreamResult = (
	logger: ((event: OpenAIOAuthServerLogEvent) => void) | undefined,
	requestId: string,
	startedAt: number,
	finishReason: string,
	usage: UsageLike,
) => {
	emitRequestLog(logger, {
		type: "chat_response",
		requestId,
		path: "/v1/chat/completions",
		status: 200,
		stream: true,
		durationMs: Date.now() - startedAt,
		finishReason,
		usage,
	})
}

export const streamChatCompletions = async (
	request: ChatRequest,
	provider: OpenAIOAuthProvider,
	logContext: {
		logger?: (event: OpenAIOAuthServerLogEvent) => void
		requestId: string
		startedAt: number
	},
): Promise<Response> => {
	const toolIndexes = new Map<string, number>()
	const toolsWithDeltas = new Set<string>()
	const created = Math.floor(Date.now() / 1000)
	const id = `chatcmpl_${crypto.randomUUID()}`
	const result = streamText({
		model: provider(request.model ?? "gpt-5.2"),
		messages: toModelMessages(request.messages ?? []),
		tools: createToolSet(request.tools),
		toolChoice: toToolChoice(request.tool_choice),
		temperature: request.temperature,
		topP: request.top_p,
		stopSequences:
			typeof request.stop === "string"
				? [request.stop]
				: Array.isArray(request.stop)
					? request.stop
					: undefined,
		maxOutputTokens: request.max_tokens,
		providerOptions: {
			openai: {
				parallelToolCalls: request.parallel_tool_calls,
				reasoningEffort: request.reasoning_effort,
			},
		},
	})

	// Hold the response until the first real part arrives. If the upstream
	// request fails before producing any output (e.g. HTTP 429), the client
	// gets a proper error status instead of a 200 with a truncated stream.
	const parts = result.fullStream[Symbol.asyncIterator]()
	let first = await parts.next()
	while (
		!first.done &&
		(first.value.type === "start" || first.value.type === "start-step")
	) {
		first = await parts.next()
	}
	if (!first.done && first.value.type === "error") {
		logChatStreamError(
			logContext.logger,
			logContext.requestId,
			logContext.startedAt,
			first.value.error,
		)
		const { status, body } = toChatStreamError(first.value.error)
		return toJsonResponse(body, status)
	}
	const remainingParts = async function* () {
		if (!first.done) {
			yield first.value
		}
		for (;;) {
			const next = await parts.next()
			if (next.done) {
				return
			}
			yield next.value
		}
	}

	const stream = new ReadableStream<Uint8Array>({
		async start(controller) {
			controller.enqueue(
				encodeSse({
					id,
					object: "chat.completion.chunk",
					created,
					model: request.model,
					choices: [
						{ index: 0, delta: { role: "assistant" }, finish_reason: null },
					],
				}),
			)

			for await (const part of remainingParts()) {
				switch (part.type) {
					case "text-delta":
						controller.enqueue(
							encodeSse({
								id,
								object: "chat.completion.chunk",
								created,
								model: request.model,
								choices: [
									{
										index: 0,
										delta: { content: part.text },
										finish_reason: null,
									},
								],
							}),
						)
						break
					case "tool-input-start": {
						const nextIndex = toolIndexes.size
						toolIndexes.set(part.id, nextIndex)
						controller.enqueue(
							encodeSse({
								id,
								object: "chat.completion.chunk",
								created,
								model: request.model,
								choices: [
									{
										index: 0,
										delta: {
											tool_calls: [
												{
													index: nextIndex,
													id: part.id,
													type: "function",
													function: { name: part.toolName, arguments: "" },
												},
											],
										},
										finish_reason: null,
									},
								],
							}),
						)
						break
					}
					case "tool-input-delta": {
						const index = toolIndexes.get(part.id)
						if (index == null) {
							break
						}
						toolsWithDeltas.add(part.id)

						controller.enqueue(
							encodeSse({
								id,
								object: "chat.completion.chunk",
								created,
								model: request.model,
								choices: [
									{
										index: 0,
										delta: {
											tool_calls: [
												{ index, function: { arguments: part.delta } },
											],
										},
										finish_reason: null,
									},
								],
							}),
						)
						break
					}
					case "tool-call": {
						// Some models (e.g. gpt-5.3-codex-spark) return tool call
						// arguments in one shot without streaming deltas. When no
						// tool-input-delta events were emitted, emit the complete
						// arguments from the final tool-call event.
						const index = toolIndexes.get(part.toolCallId)
						if (index == null || toolsWithDeltas.has(part.toolCallId)) {
							break
						}

						controller.enqueue(
							encodeSse({
								id,
								object: "chat.completion.chunk",
								created,
								model: request.model,
								choices: [
									{
										index: 0,
										delta: {
											tool_calls: [
												{
													index,
													function: {
														arguments: JSON.stringify(part.input),
													},
												},
											],
										},
										finish_reason: null,
									},
								],
							}),
						)
						break
					}
					case "finish":
						logChatStreamResult(
							logContext.logger,
							logContext.requestId,
							logContext.startedAt,
							part.finishReason,
							part.totalUsage,
						)
						controller.enqueue(
							encodeSse({
								id,
								object: "chat.completion.chunk",
								created,
								model: request.model,
								choices: [
									{
										index: 0,
										delta: {},
										finish_reason: mapFinishReason(part.finishReason),
									},
								],
							}),
						)
						controller.enqueue(
							encodeSse({
								id,
								object: "chat.completion.chunk",
								created,
								model: request.model,
								choices: [],
								usage: toUsage(part.totalUsage),
							}),
						)
						break
					case "error":
						logChatStreamError(
							logContext.logger,
							logContext.requestId,
							logContext.startedAt,
							part.error,
						)
						// The 200 status is already sent, so report the error
						// in-band and end the stream without [DONE].
						controller.enqueue(encodeSse(toChatStreamError(part.error).body))
						controller.close()
						return
				}
			}

			controller.enqueue(encodeDone())
			controller.close()
		},
	})

	return new Response(stream, {
		status: 200,
		headers: sseHeaders,
	})
}
