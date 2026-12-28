import assert from "node:assert/strict";
import { afterEach, describe, it } from "node:test";
import type { KeepaliveInput, PluginLogFields, PluginLogger, ProviderHandler, SubscriptionInput } from "@viateai/sdk";
import { ANTIGRAVITY_CLIENT_ID } from "./creds.js";
import {
  chatCompletions,
  closeAntigravityLoopback,
  imageEdits,
  imageGenerations,
  listModels,
  normalizeCredentials,
  plugin,
  responses,
  startOAuth,
  subscription,
} from "./index.js";
import {
  ANTIGRAVITY_DEFAULT_SYSTEM,
  buildAntigravityEnvelope,
  collapseAntigravityModels,
  createStreamState,
  resolveAntigravityWireModel,
  takeSseEvents,
  toOpenAIChatCompletion,
  toOpenAIStreamChunks,
} from "./translate.js";

const originalFetch = globalThis.fetch;

afterEach(async () => {
  globalThis.fetch = originalFetch;
  await closeAntigravityLoopback();
});

describe("antigravity translation", () => {
  it("appends a listed thinking tier without a prior model sync", () => {
    const envelope = buildAntigravityEnvelope({
      model: "gemini-4-neon",
      reasoning_effort: "high",
      messages: [{ role: "user", content: "hi" }],
    }, "project", "session");
    assert.equal(envelope.model, "gemini-4-neon-high");
    assert.equal(resolveAntigravityWireModel("gemini-4-neon"), "gemini-4-neon-low");
    assert.equal(resolveAntigravityWireModel("gemini-4-neon", "xhigh"), "gemini-4-neon-xhigh");
    assert.equal(resolveAntigravityWireModel("gemini-3.8-flash"), "gemini-3.8-flash-low");
    assert.equal(resolveAntigravityWireModel("gemini-3.8-flash", "medium"), "gemini-3.8-flash-medium");
    assert.equal(resolveAntigravityWireModel("gemini-4-argon"), "gemini-4-argon-low");
    assert.equal(resolveAntigravityWireModel("gemini-4-carbon"), "gemini-4-carbon-low");
    assert.equal(resolveAntigravityWireModel("gemini-4-carbon", "high"), "gemini-4-carbon-high");
    assert.equal(resolveAntigravityWireModel("gemini-4-hydrogen", "xhigh"), "gemini-4-hydrogen-xhigh");
    assert.equal(resolveAntigravityWireModel("gemini-4-hydrogen-tiered"), "gemini-4-hydrogen-tiered-high");
    assert.equal(resolveAntigravityWireModel("claude-opus-5-5", "medium"), "claude-opus-5-5-medium");
    assert.equal(resolveAntigravityWireModel("claude-sonnet-5-5"), "claude-sonnet-5-5-low");
    assert.equal(resolveAntigravityWireModel("gemini-4-neon-high", "medium"), "gemini-4-neon-medium");
    assert.equal(resolveAntigravityWireModel("gemini-4-argon-disabled"), "gemini-4-argon-disabled");
    assert.equal(resolveAntigravityWireModel("gemini-3.8-flash-tiered", "high"), "gemini-3.8-flash-tiered");
    assert.equal(resolveAntigravityWireModel("gemini-4-hydrogen-sonar", "high"), "gemini-4-hydrogen-sonar");
    assert.equal(resolveAntigravityWireModel("gpt-oss-120b-medium", "low"), "gpt-oss-120b-medium");
    assert.equal(resolveAntigravityWireModel("claude-opus-4-6-thinking", "high"), "claude-opus-4-6-thinking");
    assert.throws(
      () => resolveAntigravityWireModel("gemini-4-carbon", "xhigh"),
      (error: unknown) => statusCode(error) === 400 && /gemini-4-carbon/.test(message(error)),
    );
    assert.throws(
      () => resolveAntigravityWireModel("gemini-4-argon", "xhigh"),
      (error: unknown) => {
        assert.equal(statusCode(error), 400);
        assert.match(message(error), /xhigh/);
        assert.match(message(error), /gemini-4-argon/);
        assert.match(message(error), /low, medium, high/);
        return true;
      },
    );
    assert.throws(
      () => resolveAntigravityWireModel("gemini-4-hydrogen-tiered", "low"),
      (error: unknown) => {
        assert.equal(statusCode(error), 400);
        assert.match(message(error), /gemini-4-hydrogen-tiered/);
        return true;
      },
    );
    assert.throws(
      () => resolveAntigravityWireModel("gemini-4-neon-high", "minimal"),
      (error: unknown) => statusCode(error) === 400,
    );
    assert.throws(
      () => buildAntigravityEnvelope({
        model: "gemini-4-argon",
        reasoning_effort: "xhigh",
        messages: [{ role: "user", content: "hi" }],
      }, "project", "session"),
      (error: unknown) => statusCode(error) === 400,
    );
  });

  it("collapses only thinking suffixes listed for that model", () => {
    const listed = collapseAntigravityModels([
      { id: "gemini-4-neon-xhigh", name: "Gemini 4 Neon (XHigh)" },
      { id: "gemini-4-neon-high", name: "Gemini 4 Neon (High)" },
      { id: "gemini-4-neon-medium", name: "Gemini 4 Neon (Medium)" },
      { id: "gemini-4-neon-low", name: "Gemini 4 Neon (Low)" },
      { id: "gemini-4-hydrogen-tiered-xhigh", name: "Gemini 4 Hydrogen (XHigh)" },
      { id: "gemini-4-hydrogen-tiered-high", name: "Gemini 4 Hydrogen (High)" },
      { id: "gemini-4-hydrogen-sonar", name: "" },
      { id: "gemini-4-carbon-low", name: "Gemini 4 Carbon (Low)" },
      { id: "gemini-4-carbon-medium", name: "Gemini 4 Carbon (Medium)" },
      { id: "gemini-4-carbon-high", name: "Gemini 4 Carbon (High)" },
      { id: "gemini-4-argon-disabled", name: "Gemini 4 Argon" },
      { id: "gemini-3.8-flash-tiered", name: "" },
      { id: "gpt-oss-120b-medium", name: "GPT-OSS 120B (Medium)" },
      { id: "claude-opus-4-6-thinking", name: "Claude Opus 4.6 (Thinking)" },
    ]);
    assert.deepEqual(listed.map((model) => model.id), [
      "gemini-4-neon",
      "gemini-4-hydrogen-tiered",
      "gemini-4-hydrogen-sonar",
      "gemini-4-carbon",
      "gemini-4-argon-disabled",
      "gemini-3.8-flash-tiered",
      "gpt-oss-120b-medium",
      "claude-opus-4-6-thinking",
    ]);
    assert.equal(listed[0]?.name, "Gemini 4 Neon");
  });

  it("keeps the requested model and moves client system text onto the first user turn", () => {
    const envelope = buildAntigravityEnvelope({
      model: "antigravity/gemini-3.8-flash-tiered",
      messages: [
        { role: "system", content: "Be brief" },
        { role: "user", content: "hi" },
      ],
    }, "aicode-consumers", "user@example.com");
    assert.equal(envelope.model, "gemini-3.8-flash-tiered");
    assert.equal(envelope.project, "aicode-consumers");
    assert.equal(envelope.request.systemInstruction.parts[0]?.text, ANTIGRAVITY_DEFAULT_SYSTEM);
    assert.deepEqual(envelope.request.contents[0]?.parts.slice(0, 2), [
      { text: "Be brief" },
      { text: "hi" },
    ]);
    assert.equal(envelope.request.generationConfig.maxOutputTokens, undefined);
  });

  it("sends tool calls with the Antigravity thought-signature bypass", () => {
    const envelope = buildAntigravityEnvelope({
      model: "gemini-3.8-flash-tiered",
      messages: [
        { role: "user", content: "run" },
        {
          role: "assistant",
          tool_calls: [{
            id: "call_1",
            type: "function",
            function: { name: "read_file", arguments: "{\"path\":\"a.ts\"}" },
          }],
        },
        { role: "tool", tool_call_id: "call_1", content: "ok" },
      ],
      tools: [{ type: "function", function: { name: "read_file", parameters: { type: "object" } } }],
    }, "project", "user@example.com");
    const modelTurn = envelope.request.contents.find((entry) => entry.role === "model");
    assert.equal(modelTurn?.parts[0]?.thoughtSignature, "skip_thought_signature_validator");
    assert.deepEqual(modelTurn?.parts[0]?.functionCall, {
      id: "call_1",
      name: "read_file",
      args: { path: "a.ts" },
    });
    assert.equal(envelope.request.toolConfig && typeof envelope.request.toolConfig, "object");
  });

  it("rewrites JSON Schema tool parameters into the Gemini schema subset", () => {
    const envelope = buildAntigravityEnvelope({
      model: "gemini-4-argon-medium",
      messages: [{ role: "user", content: "hi" }],
      tools: [{
        type: "function",
        function: {
          name: "create_workspace",
          parameters: {
            $schema: "https://json-schema.org/draft/2020-12/schema",
            type: "object",
            additionalProperties: false,
            properties: {
              isolation: { type: "string", enum: ["local", "worktree"], minLength: 1 },
              prNumber: { type: "integer", exclusiveMinimum: 0, maximum: 10 },
              skip: { type: ["number", "null"] },
              labels: {
                type: "object",
                propertyNames: { type: "string" },
                additionalProperties: { type: "string" },
              },
              response: {
                anyOf: [
                  { type: "object", properties: { behavior: { type: "string", const: "allow" } } },
                ],
              },
            },
            required: ["prNumber"],
          },
        },
      }],
    }, "project", "user@example.com");
    const tools = envelope.request.tools?.[0] as { functionDeclarations: Array<{ parameters: unknown }> };
    assert.deepEqual(tools.functionDeclarations[0]?.parameters, {
      type: "object",
      additionalProperties: false,
      properties: {
        isolation: { type: "string", enum: ["local", "worktree"], minLength: 1 },
        prNumber: { type: "integer", minimum: 0, maximum: 10 },
        skip: { type: "number", nullable: true },
        labels: { type: "object", additionalProperties: { type: "string" } },
        response: {
          anyOf: [
            { type: "object", properties: { behavior: { type: "string", enum: ["allow"] } } },
          ],
        },
      },
      required: ["prNumber"],
    });
  });

  it("flattens Claude tool schemas Vertex rejects as draft 2020-12", () => {
    const envelope = buildAntigravityEnvelope({
      model: "claude-opus-5-5",
      messages: [{ role: "user", content: "hi" }],
      tools: [
        {
          type: "function",
          function: {
            name: "todo",
            parameters: {
              type: "object",
              additionalProperties: false,
              properties: {
                task: {
                  description: "verbatim task content; array targets several (not start)",
                  anyOf: [
                    { type: "string" },
                    { type: "array", items: { type: "string" } },
                  ],
                },
                items: { type: "array", items: { type: "string" }, minItems: 1 },
                title: { type: "string", minLength: 1, default: "Tasks" },
              },
              required: ["task"],
            },
          },
        },
        {
          type: "function",
          function: {
            name: "respond_to_permission",
            parameters: {
              type: "object",
              properties: {
                response: {
                  anyOf: [
                    {
                      type: "object",
                      additionalProperties: false,
                      properties: { behavior: { type: "string", const: "allow" } },
                      required: ["behavior"],
                    },
                    {
                      type: "object",
                      additionalProperties: false,
                      properties: {
                        behavior: { type: "string", const: "deny" },
                        message: { type: "string" },
                      },
                      required: ["behavior"],
                    },
                  ],
                },
              },
              required: ["response"],
            },
          },
        },
      ],
    }, "project", "user@example.com");
    const tools = envelope.request.tools?.[0] as { functionDeclarations: Array<{ name: string; parameters: unknown }> };
    assert.deepEqual(tools.functionDeclarations[0]?.parameters, {
      type: "object",
      additionalProperties: false,
      properties: {
        task: {
          description: "verbatim task content; array targets several (not start)",
          type: "string",
        },
        items: { type: "array", items: { type: "string" } },
        title: { type: "string" },
      },
      required: ["task"],
    });
    assert.deepEqual(tools.functionDeclarations[1]?.parameters, {
      type: "object",
      properties: {
        response: {
          type: "object",
          additionalProperties: false,
          properties: {
            behavior: { type: "string", enum: ["allow", "deny"] },
            message: { type: "string" },
          },
          required: ["behavior"],
        },
      },
      required: ["response"],
    });
  });

  it("maps thoughts, text, and usage into an OpenAI completion", () => {
    const completion = toOpenAIChatCompletion("gemini-3.8-flash-tiered", {
      response: {
        candidates: [{
          finishReason: "STOP",
          content: { parts: [{ thought: true, text: "think" }, { text: "answer" }] },
        }],
        usageMetadata: { promptTokenCount: 3, candidatesTokenCount: 2, thoughtsTokenCount: 4, totalTokenCount: 9 },
      },
    });
    const message = (completion.choices as Array<{ message: Record<string, unknown> }>)[0]?.message;
    assert.equal(message?.content, "answer");
    assert.equal(message?.reasoning_content, "think");
    assert.deepEqual(completion.usage, {
      prompt_tokens: 3,
      completion_tokens: 6,
      total_tokens: 9,
      completion_tokens_details: { reasoning_tokens: 4 },
    });
  });

  it("turns upstream SSE into OpenAI chunks", () => {
    const state = createStreamState();
    const taken = takeSseEvents([
      `data: ${JSON.stringify({
        response: {
          candidates: [{ content: { parts: [{ thought: true, text: "a" }, { text: "b" }] }, finishReason: "STOP" }],
          usageMetadata: { promptTokenCount: 1, candidatesTokenCount: 1, thoughtsTokenCount: 1 },
        },
      })}`,
      "",
      "",
    ].join("\n"));
    const frames = taken.events.flatMap((event) => toOpenAIStreamChunks("gemini-3.8-flash-tiered", event, state));
    assert.equal(frames[0]?.choices && (frames[0].choices as Array<{ delta: { reasoning_content?: string } }>)[0]?.delta.reasoning_content, "a");
    assert.equal((frames[1]?.choices as Array<{ delta: { content?: string } }>)[0]?.delta.content, "b");
    assert.equal(frames.at(-1)?.usage && (frames.at(-1)?.usage as { completion_tokens: number }).completion_tokens, 2);
  });
});

describe("antigravity provider", () => {
  it("normalizes a pasted token payload", () => {
    const normalized = normalizeCredentials({
      access_token: "access",
      refresh_token: "refresh",
      expires_in: 3600,
      email: "user@example.com",
      providerSpecificData: { projectId: "aicode-consumers" },
    });
    const credentials = normalized.credentials as { projectId: string; refreshToken: string; expiresAt: string };
    assert.equal(credentials.projectId, "aicode-consumers");
    assert.equal(credentials.refreshToken, "refresh");
    assert.equal(normalized.displayLabel, "user@example.com");
    assert.ok(Date.parse(credentials.expiresAt) > Date.now());
  });

  it("opens a loopback callback and points Google at it", async () => {
    const started = await startOAuth({
      connectionId: "c1",
      credentials: {},
      callbackUrl: "http://127.0.0.1:4317/api/admin/oauth/callback?state=state-1",
    });
    assert.equal(started.type, "authorization_url");
    if (started.type !== "authorization_url") return;
    const url = new URL(started.authorizationUrl);
    assert.equal(url.origin, "https://accounts.google.com");
    assert.equal(url.searchParams.get("client_id"), ANTIGRAVITY_CLIENT_ID);
    assert.match(ANTIGRAVITY_CLIENT_ID, /\.apps\.googleusercontent\.com$/);
    assert.equal(url.searchParams.get("state"), "state-1");
    const redirect = new URL(url.searchParams.get("redirect_uri") ?? "");
    assert.equal(redirect.hostname, "127.0.0.1");
    assert.equal(redirect.pathname, "/callback");
  });

  it("posts chat to Cloud Code and falls over after a 503", async () => {
    const urls: string[] = [];
    globalThis.fetch = async (input) => {
      const url = String(input);
      urls.push(url);
      if (url.includes("daily-cloudcode-pa")) return new Response("busy", { status: 503 });
      return Response.json({
        response: {
          candidates: [{ finishReason: "STOP", content: { parts: [{ text: "ok" }] } }],
          usageMetadata: { promptTokenCount: 1, candidatesTokenCount: 1, totalTokenCount: 2 },
        },
      });
    };
    const result = await chatCompletions(
      { body: { model: "gemini-3.8-flash-tiered", messages: [{ role: "user", content: "hi" }] }, headers: {} },
      connection(),
    );
    assert.equal(result.status, 200);
    assert.equal(urls.length, 2);
    assert.match(urls[1] ?? "", /cloudcode-pa\.googleapis\.com\/v1internal:generateContent$/);
    const body = JSON.parse(await new Response(result.body).text()) as { choices: Array<{ message: { content: string } }> };
    assert.equal(body.choices[0]?.message.content, "ok");
  });

  it("lists live model ids and skips internal ones", async () => {
    let userAgent = "";
    globalThis.fetch = async (_input, init) => {
      userAgent = new Headers(init?.headers).get("user-agent") ?? "";
      return Response.json({
        models: {
          "gemini-3.8-flash-tiered": { displayName: "Gemini 3.8 Flash" },
          "internal-model": { displayName: "Hidden", isInternal: true },
        },
      });
    };
    const listed = await listModels({ headers: {} }, connection());
    assert.deepEqual(listed.data.map((model) => model.id), [
      "gemini-3.8-flash-tiered",
      "gemini-3.1-flash-image",
    ]);
    assert.equal(listed.data[0]?.name, "Gemini 3.8 Flash");
    assert.equal(userAgent, "antigravity/hub/2.29.0 darwin/arm64");
  });

  it("collapses thinking-level suffixes and sends the spliced id upstream", async () => {
    let seenModel = "";
    globalThis.fetch = async (input, init) => {
      const url = String(input);
      if (url.includes("fetchAvailableModels") || init?.body === "{}") {
        return Response.json({
          models: {
            "gemini-3.8-flash-low": { displayName: "Gemini 3.8 Flash (Low)" },
            "gemini-3.8-flash-high": { displayName: "Gemini 3.8 Flash (High)" },
            "gemini-4-argon-high": { displayName: "Gemini 4 Argon (High)" },
            "gemini-3.8-flash-tiered": { displayName: "Gemini 3.8 Flash" },
            "claude-opus-4-6-thinking": { displayName: "Claude Opus 4.6 Thinking" },
            "gpt-oss-120b-medium": { displayName: "gpt-oss 120b medium" },
          },
        });
      }
      seenModel = String(record(JSON.parse(String(init?.body))).model);
      return Response.json({
        response: {
          candidates: [{ finishReason: "STOP", content: { parts: [{ text: "ok" }] } }],
        },
      });
    };
    const listed = await listModels({ headers: {} }, connection());
    assert.deepEqual(listed.data.map((model) => model.id), [
      "gemini-3.8-flash",
      "gemini-4-argon",
      "gemini-3.8-flash-tiered",
      "claude-opus-4-6-thinking",
      "gpt-oss-120b-medium",
      "gemini-3.1-flash-image",
    ]);
    assert.equal(listed.data[0]?.name, "Gemini 3.8 Flash");
    assert.equal(resolveAntigravityWireModel("gemini-3.8-flash", "high"), "gemini-3.8-flash-high");
    assert.equal(resolveAntigravityWireModel("gemini-4-argon"), "gemini-4-argon-low");
    assert.equal(resolveAntigravityWireModel("gemini-3.8-flash-tiered", "high"), "gemini-3.8-flash-tiered");
    assert.equal(resolveAntigravityWireModel("gpt-oss-120b-medium", "low"), "gpt-oss-120b-medium");
    const result = await chatCompletions(
      { body: { model: "gemini-3.8-flash", reasoning_effort: "high", messages: [{ role: "user", content: "hi" }] }, headers: {} },
      connection(),
    );
    assert.equal(result.status, 200);
    assert.equal(result.upstreamModel, "gemini-3.8-flash-high");
    assert.equal(seenModel, "gemini-3.8-flash-high");
    const completion = JSON.parse(await new Response(result.body).text()) as { model?: string };
    assert.equal(completion.model, "gemini-3.8-flash");
    const responded = await responses(
      { body: { model: "gemini-3.8-flash", input: "hi", reasoning: { effort: "low" } }, headers: {} },
      connection(),
    );
    assert.equal(responded.status, 200);
    assert.equal(responded.upstreamModel, "gemini-3.8-flash-low");
    assert.equal(seenModel, "gemini-3.8-flash-low");
  });

  it("rejects a reasoning effort that the model does not list", async () => {
    let called = false;
    globalThis.fetch = async () => {
      called = true;
      return new Response("nope", { status: 500 });
    };
    const chat = await chatCompletions(
      { body: { model: "gemini-4-argon", reasoning_effort: "xhigh", messages: [{ role: "user", content: "hi" }] }, headers: {} },
      connection(),
    );
    assert.equal(chat.status, 400);
    const chatBody = JSON.parse(await new Response(chat.body).text()) as { error?: { message?: string; type?: string } };
    assert.equal(chatBody.error?.type, "invalid_request_error");
    assert.match(chatBody.error?.message ?? "", /xhigh/);
    const resp = await responses(
      { body: { model: "gemini-4-hydrogen-tiered", input: "hi", reasoning: { effort: "low" } }, headers: {} },
      connection(),
    );
    assert.equal(resp.status, 400);
    const respBody = JSON.parse(await new Response(resp.body).text()) as { error?: { message?: string; type?: string } };
    assert.equal(respBody.error?.type, "invalid_request_error");
    assert.match(respBody.error?.message ?? "", /low/);
    assert.equal(called, false);
  });

  it("generates Nano Banana images through Cloud Code", async () => {
    let seenBody: unknown;
    globalThis.fetch = async (input, init) => {
      assert.match(String(input), /\/v1internal:generateContent$/);
      seenBody = JSON.parse(String(init?.body));
      return Response.json({
        response: {
          candidates: [{
            content: {
              parts: [
                { text: "a horse" },
                { inlineData: { mimeType: "image/png", data: "aW1n" } },
              ],
            },
          }],
        },
      });
    };
    const result = await imageGenerations(
      { body: { model: "gemini-3.1-flash-image", prompt: "a horse", size: "1792x1024", n: 1 }, headers: {} },
      connection(),
    );
    assert.equal(result.status, 200);
    assert.equal(result.upstreamModel, "gemini-3.1-flash-image");
    const envelope = record(seenBody);
    assert.equal(envelope.requestType, "image_gen");
    assert.equal(envelope.model, "gemini-3.1-flash-image");
    const request = record(envelope.request);
    const generation = record(request.generationConfig);
    assert.equal(record(generation.imageConfig).aspectRatio, "16:9");
    const payload = JSON.parse(await new Response(result.body).text()) as { data: Array<{ b64_json: string }> };
    assert.equal(payload.data[0]?.b64_json, "aW1n");
  });

  it("sends edit references as inline image parts", async () => {
    let seenBody: unknown;
    globalThis.fetch = async (_input, init) => {
      seenBody = JSON.parse(String(init?.body));
      return Response.json({
        response: { candidates: [{ content: { parts: [{ inlineData: { data: "ZWRpdA" } }] } }] },
      });
    };
    const result = await imageEdits(
      {
        body: {
          model: "gemini-3.1-flash-image",
          prompt: "make it blue",
          images: [{ b64_json: "cG5n", media_type: "image/png" }],
        },
        headers: {},
      },
      connection(),
    );
    assert.equal(result.status, 200);
    const request = record(record(seenBody).request);
    const contents = request.contents;
    assert.ok(Array.isArray(contents));
    const first = record(contents[0]);
    const parts = first.parts;
    assert.ok(Array.isArray(parts));
    assert.deepEqual(record(parts[0]).inlineData, { mimeType: "image/png", data: "cG5n" });
  });
});

describe("antigravity responses", () => {
  it("registers a responses handler", () => {
    let registered: { responses?: unknown } | undefined;
    plugin.register({
      registerProvider(handler) {
        registered = handler;
      },
      log: quietLog(),
    });
    assert.equal(typeof registered?.responses, "function");
  });

  it("translates a responses request into Cloud Code and returns a response object", async () => {
    let seenBody: unknown;
    globalThis.fetch = async (_input, init) => {
      seenBody = JSON.parse(String(init?.body));
      return Response.json({
        response: {
          candidates: [{
            finishReason: "STOP",
            content: { parts: [{ thought: true, text: "think" }, { text: "answer" }, { functionCall: { id: "call_1", name: "read_file", args: { path: "a.ts" } } }] },
          }],
          usageMetadata: { promptTokenCount: 4, candidatesTokenCount: 2, thoughtsTokenCount: 1, totalTokenCount: 7, cachedContentTokenCount: 3 },
        },
      });
    };
    const result = await responses({
      body: {
        model: "antigravity/gemini-3.8-flash-tiered",
        instructions: "Be brief",
        input: "hi",
        max_output_tokens: 32,
        tool_choice: "required",
        tools: [{ type: "function", name: "read_file", parameters: { type: "object" } }],
      },
      headers: {},
      signal: AbortSignal.timeout(5_000),
    }, connection());
    assert.equal(result.status, 200);
    assert.equal(result.parseUsage?.name, "parseOpenAIResponsesUsage");
    const envelope = record(seenBody);
    const request = record(envelope.request);
    const contents = request.contents;
    assert.ok(Array.isArray(contents));
    const first = record(contents[0]);
    const parts = first.parts;
    assert.ok(Array.isArray(parts));
    assert.equal(record(parts[0]).text, "Be brief");
    assert.equal(record(parts[1]).text, "hi");
    assert.equal(record(request.generationConfig).maxOutputTokens, 32);
    assert.equal(record(record(request.toolConfig).functionCallingConfig).mode, "ANY");
    const body = JSON.parse(await new Response(result.body).text()) as {
      object: string;
      status: string;
      output: Array<{ type: string; text?: string; name?: string; content?: Array<{ text?: string }> }>;
      usage: { input_tokens: number; output_tokens: number; input_tokens_details?: { cached_tokens: number } };
    };
    assert.equal(body.object, "response");
    assert.equal(body.status, "completed");
    assert.equal(body.output.find((item) => item.type === "message")?.content?.[0]?.text, "answer");
    assert.equal(body.output.find((item) => item.type === "function_call")?.name, "read_file");
    assert.deepEqual(body.usage, {
      input_tokens: 4,
      output_tokens: 3,
      total_tokens: 7,
      input_tokens_details: { cached_tokens: 3 },
      output_tokens_details: { reasoning_tokens: 1 },
    });
    assert.deepEqual(result.parseUsage?.([body]), {
      inputTokens: 4,
      outputTokens: 3,
      cacheReadTokens: 3,
      cacheWriteTokens: 0,
    });
  });

  it("streams responses events and puts usage on response.completed", async () => {
    globalThis.fetch = async (input) => {
      assert.match(String(input), /streamGenerateContent/);
      return new Response([
        `data: ${JSON.stringify({
          response: {
            candidates: [{ content: { parts: [{ text: "hi" }] }, finishReason: "STOP" }],
            usageMetadata: { promptTokenCount: 2, candidatesTokenCount: 1, totalTokenCount: 3 },
          },
        })}`,
        "",
        "",
      ].join("\n"), { headers: { "content-type": "text/event-stream" } });
    };
    const result = await responses({
      body: { model: "gemini-3.8-flash-tiered", input: "hi", stream: true },
      headers: {},
      signal: AbortSignal.timeout(5_000),
    }, connection());
    const text = await new Response(result.body).text();
    const events = text.split("\n\n").flatMap((block) => {
      const data = block.split("\n").find((line) => line.startsWith("data:"));
      return data ? [JSON.parse(data.slice(5)) as { type?: string; delta?: string; response?: { usage?: unknown } }] : [];
    });
    assert.deepEqual(events.map((event) => event.type), [
      "response.created",
      "response.in_progress",
      "response.output_item.added",
      "response.content_part.added",
      "response.output_text.delta",
      "response.output_text.done",
      "response.content_part.done",
      "response.output_item.done",
      "response.completed",
    ]);
    assert.equal(events.find((event) => event.type === "response.output_text.delta")?.delta, "hi");
    const completed = events.find((event) => event.type === "response.completed");
    assert.deepEqual(result.parseUsage?.([completed]), {
      inputTokens: 2,
      outputTokens: 1,
      cacheReadTokens: 0,
      cacheWriteTokens: 0,
    });
  });

  it("rejects stored response ids without calling upstream", async () => {
    globalThis.fetch = async () => {
      throw new Error("responses should not call upstream");
    };
    const result = await responses({
      body: { model: "gemini-3.8-flash-tiered", previous_response_id: "resp_prev", input: "hi" },
      headers: {},
      signal: AbortSignal.timeout(5_000),
    }, connection());
    assert.equal(result.status, 400);
    const body = JSON.parse(await new Response(result.body).text()) as { error: { message: string } };
    assert.match(body.error.message, /previous_response_id/);
  });
});

describe("antigravity oauth grant", () => {
  for (const [login, credentials] of [["fresh login", {}], ["repeat login", { refreshToken: "old-refresh" }]] as const) {
    it(`requests consumer and existing Cloud Code scopes with offline consent on ${login}`, async () => {
      const { authorizationUrl } = await startTestOAuth(registeredProvider(), credentials);
      const params = new URL(authorizationUrl).searchParams;
      const scopes = params.get("scope")?.split(" ") ?? [];
      for (const scope of [
        "https://www.googleapis.com/auth/cloud-platform",
        "openid",
        "email",
        "profile",
        "offline_access",
        "https://www.googleapis.com/auth/aicode",
        "https://www.googleapis.com/auth/userinfo.email",
        "https://www.googleapis.com/auth/userinfo.profile",
        "https://www.googleapis.com/auth/cclog",
        "https://www.googleapis.com/auth/experimentsandconfigs",
      ]) {
        assert.ok(scopes.includes(scope), `missing requested scope: ${scope}`);
      }
      assert.equal(params.get("access_type"), "offline");
      assert.equal(params.get("prompt"), "consent");
    });
  }

  it("does not return a replacement SDK write when repeat login omits aicode", async () => {
    const provider = registeredProvider();
    const credentials = { accessToken: "old-access", refreshToken: "old-refresh", projectId: "project" };
    const { session } = await startTestOAuth(provider, credentials);
    globalThis.fetch = async (input) => tokenResponse(input, {
      access_token: "new-access",
      refresh_token: "new-refresh",
      expires_in: 3600,
      scope: "openid email profile https://www.googleapis.com/auth/cloud-platform",
    });
    await assert.rejects(
      () => provider.exchangeOAuth({ connectionId: "c1", credentials, code: "test-code", session }),
      /required permissions/,
    );
  });

  const validScopes = ["openid", "email", "profile", "https://www.googleapis.com/auth/cloud-platform", "https://www.googleapis.com/auth/aicode"];
  const validGrant = { access_token: "new-access", refresh_token: "new-refresh", expires_in: 3600, scope: validScopes.join(" ") };

  for (const [missing, overrides, message] of [
    ["access token", { access_token: undefined }, /did not include an access token/],
    ["refresh token", { refresh_token: undefined }, /required permissions/],
    ["scope", { scope: undefined }, /required permissions/],
    ["all grants", { scope: "" }, /required permissions/],
    ...validScopes.slice(0, 4).map((scope) => [scope, { scope: validScopes.filter((entry) => entry !== scope).join(" ") }, /required permissions/] as const),
  ] as const) {
    it(`rejects an incomplete exchange without ${missing} rather than reusing prior grants`, async () => {
      const provider = registeredProvider();
      const credentials = { accessToken: "old-access", refreshToken: "old-refresh", scopes: validScopes };
      const { session } = await startTestOAuth(provider, credentials);
      let discovered = false;
      globalThis.fetch = async (input) => {
        if (String(input) !== "https://oauth2.googleapis.com/token") discovered = true;
        return tokenResponse(input, { ...validGrant, ...overrides });
      };
      await assert.rejects(() => provider.exchangeOAuth({ connectionId: "c1", credentials, code: "test-code", session }), message);
      assert.equal(discovered, false);
    });
  }

  for (const [form, granted] of [
    ["short aliases", [...validScopes, "offline_access"]],
    ["full aliases without offline_access echo", [
      "https://www.googleapis.com/auth/cloud-platform",
      "openid",
      "https://www.googleapis.com/auth/userinfo.email",
      "https://www.googleapis.com/auth/userinfo.profile",
      "https://www.googleapis.com/auth/aicode",
      "https://www.googleapis.com/auth/cclog",
    ]],
  ] as const) {
    it(`writes only the actual normalized grant for ${form}`, async () => {
      const provider = registeredProvider();
      const credentials = { accessToken: "old-access", refreshToken: "old-refresh", scopes: ["https://www.googleapis.com/auth/experimentsandconfigs"] };
      const { session } = await startTestOAuth(provider, credentials);
      globalThis.fetch = async (input) => tokenResponse(input, {
        ...validGrant,
        scope: `  ${granted.join("  ")} ${granted[0]} `,
      });
      const written = await provider.exchangeOAuth({ connectionId: "c1", credentials, code: "test-code", session });
      const saved = record(written.credentials);
      assert.deepEqual(saved.scopes, granted);
      assert.ok(saved.accessToken === validGrant.access_token, "expected the newly issued access token");
      assert.ok(saved.refreshToken === validGrant.refresh_token, "expected the newly issued refresh token");
      assert.equal(saved.projectId, "project");
    });
  }

  it("sanitizes a malformed callback URL before opening the loopback listener", async () => {
    const provider = registeredProvider();
    await assert.rejects(
      () => provider.startOAuth({ connectionId: "c1", credentials: {}, callbackUrl: "not-a-url?private=mock-sensitive" }),
      (error: unknown) => error instanceof Error && error.message === "Antigravity OAuth callback URL is invalid"
        && !("input" in error) && error.cause === undefined,
    );
  });

  it("forwards a loopback authorization code and state to the admin callback", async () => {
    const provider = registeredProvider();
    const { authorizationUrl } = await startTestOAuth(provider, {});
    const redirect = new URL(new URL(authorizationUrl).searchParams.get("redirect_uri") ?? "");
    redirect.searchParams.set("code", "test-code");
    redirect.searchParams.set("state", "test-state");
    const response = await originalFetch(redirect, { redirect: "manual", signal: AbortSignal.timeout(5_000) });
    assert.equal(response.status, 302);
    const next = new URL(response.headers.get("location") ?? "");
    assert.equal(next.pathname, "/api/admin/oauth/callback");
    assert.ok(next.searchParams.get("code") === "test-code", "expected the original authorization code");
    assert.ok(next.searchParams.get("state") === "test-state", "expected the original state");
  });

  it("forwards a loopback denial without OAuth provider error details", async () => {
    const provider = registeredProvider();
    const { authorizationUrl, session } = await startTestOAuth(provider, {});
    const redirect = new URL(new URL(authorizationUrl).searchParams.get("redirect_uri") ?? "");
    redirect.searchParams.set("error", "access_denied");
    redirect.searchParams.set("error_description", "mock-sensitive");
    const response = await originalFetch(redirect, { redirect: "manual", signal: AbortSignal.timeout(5_000) });
    assert.equal(response.status, 302);
    const next = new URL(response.headers.get("location") ?? "");
    assert.equal(next.searchParams.has("error_description"), false);
    assert.equal(next.searchParams.has("code"), false);
    await assert.rejects(
      () => provider.exchangeOAuth({ connectionId: "c1", credentials: {}, session }),
      { message: "Antigravity OAuth callback is missing code or redirect" },
    );
  });

  for (const [source, fetchToken, message, status] of [
    ["upstream HTTP failure", async () => Response.json({ error: "mock-sensitive", error_description: "mock-sensitive" }, { status: 400 }),
      "Antigravity token request failed (400)", "needs_reauth"],
    ["transport failure", async () => { throw new Error("mock-sensitive"); }, "Antigravity token request failed", "failed"],
  ] as const) {
    it(`keeps ${source} details out of exchange failures and refresh logs`, async () => {
      const provider = registeredProvider();
      const credentials = expiredCredentials();
      const { session } = await startTestOAuth(provider, credentials);
      globalThis.fetch = fetchToken;
      await assert.rejects(
        () => provider.exchangeOAuth({ connectionId: "c1", credentials, code: "test-code", session }),
        (error: unknown) => error instanceof Error && error.message === message && error.cause === undefined,
      );
      const logs: unknown[] = [];
      const input = keepaliveInput(credentials);
      input.log.warn = (fields: PluginLogFields | string, text?: string) => { logs.push({ fields, text }); };
      assert.deepEqual(await provider.keepalive(input), { status, error: message });
      assert.deepEqual(logs, [{ fields: { status, error: message }, text: "token refresh failed" }]);
    });
  }
});

describe("antigravity stored grants and quota", () => {
  const aicode = "https://www.googleapis.com/auth/aicode";
  const cloud = "https://www.googleapis.com/auth/cloud-platform";

  it("does not write changed grants when refresh omits a usable access token", async () => {
    const provider = registeredProvider();
    const credentials = { ...expiredCredentials(), scopes: [cloud] };
    globalThis.fetch = async () => Response.json({ scope: aicode, expires_in: 3600 });
    assert.deepEqual(await provider.keepalive(keepaliveInput(credentials)), {
      status: "failed",
      error: "Antigravity token response did not include an access token",
    });
  });

  for (const [description, stored, echoedScope, expected, expectsNotice] of [
    ["keeps an unknown legacy grant unknown", {}, undefined, undefined, false],
    ["retains a grant from a legacy scope string", { scope: `  openid\t${aicode}  openid  ` }, undefined, ["openid", aicode], false],
    ["retains a known grant without aicode", { scopes: [` ${cloud} `, cloud] }, undefined, [cloud], true],
    ["retains a known empty grant", { scopes: [] }, undefined, [], true],
    ["learns scopes when an unknown grant is refreshed", {}, aicode, [aicode], false],
    ["notices when refresh removes aicode", { scopes: [aicode] }, ` ${cloud} ${cloud} `, [cloud], true],
    ["removes the notice when refresh grants aicode", { scopes: [cloud] }, aicode, [aicode], false],
    ["replaces a known grant with a returned empty scope", { scopes: [aicode] }, "", [], true],
    ["learns an explicitly empty grant on legacy refresh", {}, "   ", [], true],
  ] as const) {
    it(`${description} and preserves the live quota`, async () => {
      const provider = registeredProvider();
      globalThis.fetch = async (input) => {
        const url = String(input);
        if (url === "https://oauth2.googleapis.com/token") {
          return Response.json({ access_token: "refreshed", expires_in: 3600, scope: echoedScope });
        }
        if (url.endsWith(":retrieveUserQuota")) {
          return Response.json({ buckets: [{ modelId: "gemini-3.8-flash-tiered", remainingFraction: 0.5 }] });
        }
        return new Response(null, { status: 404 });
      };
      const refreshed = await provider.keepalive(keepaliveInput({ ...expiredCredentials(), ...stored }));
      assert.equal(refreshed.status, "ok");
      const saved = record(refreshed.credentials);
      assert.ok(saved.accessToken === "refreshed", "expected the refreshed access token");
      assert.equal(Object.hasOwn(saved, "scopes"), expected !== undefined);
      assert.deepEqual(saved.scopes, expected);
      const quota = await provider.subscription(subscriptionInput(saved));
      assert.equal(quota.status, "ok");
      assert.equal(quota.usages?.find((usage) => usage.type === "gemini-3.8-flash-tiered")?.remaining, 50);
      assert.equal(quota.usages?.find((usage) => usage.type === "aicode-reauth")?.label,
        expectsNotice ? "Sign in again to grant https://www.googleapis.com/auth/aicode" : undefined);
    });
  }
});

describe("antigravity subscription", () => {
  it("registers a subscription handler", () => {
    let registered: { subscription?: unknown } | undefined;
    plugin.register({
      registerProvider(handler) {
        registered = handler;
      },
      log: quietLog(),
    });
    assert.equal(typeof registered?.subscription, "function");
  });

  it("maps live quota, weekly families, and catalog buckets that are not stale-full", async () => {
    const bodies: unknown[] = [];
    globalThis.fetch = async (input, init) => {
      const url = String(input);
      bodies.push(JSON.parse(String(init?.body)));
      assert.equal(new Headers(init?.headers).get("authorization"), "Bearer access");
      if (url.endsWith(":retrieveUserQuotaSummary")) {
        return Response.json({
          quotaSummary: {
            groups: [
              {
                displayName: "Gemini Models",
                buckets: [
                  { bucketId: "gemini-5h", displayName: "5h", remainingFraction: 0.5 },
                  { bucketId: "gemini-weekly", displayName: "Weekly", remainingFraction: 0.4, resetTime: "2026-11-14T00:00:00Z" },
                ],
              },
              {
                displayName: "Claude and GPT models",
                buckets: [{ displayName: "Weekly", remainingFraction: 1, disabled: true }],
              },
            ],
          },
        });
      }
      if (url.endsWith(":retrieveUserQuota")) {
        return Response.json({
          buckets: [
            { modelId: "models/gemini-3.8-flash-tiered", remainingFraction: 0.25, resetTime: "2026-11-07T12:00:00Z" },
            { modelId: "hidden-model", remainingFraction: 0.1, resetTime: "2026-11-07T12:00:00Z" },
            { modelId: "claude-opus", remainingFraction: 0 },
          ],
        });
      }
      if (url.includes("fetchAvailableModels")) {
        return Response.json({
          models: {
            "gemini-3.8-flash-tiered": { displayName: "Gemini 3.8 Flash", quotaInfo: { remainingFraction: 1, resetTime: "2026-11-07T12:00:00Z" } },
            "hidden-model": { displayName: "Hidden", isInternal: true, quotaInfo: { remainingFraction: 0.1 } },
            "stale-full": { displayName: "Stale", quotaInfo: { remainingFraction: 1, resetTime: "2026-11-07T12:00:00Z" } },
            "partial-only": { displayName: "Partial", quotaInfo: { remainingFraction: 0.5, resetTime: "2026-11-07T18:00:00Z" } },
            "tab-complete": { displayName: "Tab", quotaInfo: { remainingFraction: 1 } },
          },
        });
      }
      return new Response("missing", { status: 404 });
    };
    const result = await subscription(subscriptionInput({
      accessToken: "access",
      refreshToken: "refresh",
      projectId: "aicode-consumers",
      tier: "g1-ultra-tier",
    }));
    assert.equal(result.status, "ok");
    if (result.status !== "ok") return;
    assert.equal(result.plan, "Ultra");
    assert.equal(result.nextDueMs, 5 * 60 * 1000);
    assert.ok(bodies.every((body) => record(body).project === "aicode-consumers"));
    assert.deepEqual(result.usages, [
      {
        type: "gemini-3.8-flash-tiered",
        label: "Gemini 3.8 Flash",
        group: "Models",
        unit: "percent",
        used: 75,
        limit: 100,
        remaining: 25,
        resetsAt: "2026-11-07T12:00:00.000Z",
        reported: true,
      },
      {
        type: "claude-opus",
        label: "claude-opus",
        group: "Models",
        unit: "percent",
        used: 100,
        limit: 100,
        remaining: 0,
        reported: true,
      },
      {
        type: "partial-only",
        label: "Partial",
        group: "Models",
        unit: "percent",
        used: 50,
        limit: 100,
        remaining: 50,
        resetsAt: "2026-11-07T18:00:00.000Z",
        reported: true,
      },
      {
        type: "tab-complete",
        label: "Tab",
        group: "Models",
        unit: "percent",
        used: 0,
        limit: null,
        remaining: null,
        unlimited: true,
        reported: true,
      },
      {
        type: "weekly:gemini",
        label: "Gemini Models",
        group: "Weekly",
        unit: "percent",
        used: 60,
        limit: 100,
        remaining: 40,
        resetsAt: "2026-11-14T00:00:00.000Z",
        reported: true,
      },
    ]);
  });

  it("fails over quota hosts and still reads a top-level weekly summary", async () => {
    const urls: string[] = [];
    globalThis.fetch = async (input) => {
      const url = String(input);
      urls.push(url);
      if (url.endsWith(":retrieveUserQuota")) {
        if (url.includes("daily-cloudcode-pa")) return new Response("busy", { status: 503 });
        return Response.json({
          buckets: [{ modelId: "gemini-3.8-flash-tiered", remainingFraction: "0.5", resetTime: 1_778_000_000 }],
        });
      }
      if (url.endsWith(":retrieveUserQuotaSummary")) {
        if (url.includes("daily-cloudcode-pa")) return new Response("busy", { status: 500 });
        return Response.json({
          groups: [{ displayName: "Claude and GPT models", buckets: [{ bucketId: "weekly", remainingFraction: 0.2 }] }],
        });
      }
      return new Response("missing", { status: 404 });
    };
    const result = await subscription(subscriptionInput({ accessToken: "access", projectId: "project" }));
    assert.equal(result.status, "ok");
    if (result.status !== "ok") return;
    assert.equal(result.plan, "Antigravity");
    assert.deepEqual(urls.filter((url) => url.endsWith(":retrieveUserQuota")), [
      "https://daily-cloudcode-pa.googleapis.com/v1internal:retrieveUserQuota",
      "https://cloudcode-pa.googleapis.com/v1internal:retrieveUserQuota",
    ]);
    assert.deepEqual(result.usages?.map((usage) => usage.type), ["gemini-3.8-flash-tiered", "weekly:claude-gpt"]);
    assert.equal(result.usages?.[0]?.used, 50);
    assert.equal(result.usages?.[0]?.resetsAt, new Date(1_778_000_000 * 1000).toISOString());
    assert.equal(result.usages?.[1]?.remaining, 20);
  });

  it("waits for keepalive when the stored token is expired but refreshable", async () => {
    globalThis.fetch = async () => {
      throw new Error("quota should not be fetched");
    };
    const warnings: string[] = [];
    const result = await subscription(subscriptionInput({
      accessToken: "access",
      refreshToken: "refresh",
      projectId: "project",
      expiresAt: "2000-01-01T00:00:00.000Z",
    }, warnings));
    assert.deepEqual(result, { status: "failed", error: "Antigravity access token expired; waiting for refresh" });
    assert.deepEqual(warnings, ["subscription refresh failed"]);
  });

  it("asks for reauth when the token is expired and cannot be refreshed", async () => {
    const result = await subscription(subscriptionInput({
      accessToken: "access",
      projectId: "project",
      expiresAt: "2000-01-01T00:00:00.000Z",
    }));
    assert.deepEqual(result, { status: "needs_reauth", error: "Antigravity access token expired" });
  });

  it("does not fetch the summary after the quota endpoint rejects the token", async () => {
    const urls: string[] = [];
    globalThis.fetch = async (input) => {
      urls.push(String(input));
      return new Response("denied", { status: 401 });
    };
    const refreshable = await subscription(subscriptionInput({
      accessToken: "access",
      refreshToken: "refresh",
      projectId: "project",
    }));
    const expired = await subscription(subscriptionInput({ accessToken: "access", projectId: "project" }));
    assert.deepEqual(refreshable, { status: "failed", error: "Antigravity access token was rejected" });
    assert.deepEqual(expired, { status: "needs_reauth", error: "Antigravity session expired" });
    assert.deepEqual(urls, [
      "https://daily-cloudcode-pa.googleapis.com/v1internal:retrieveUserQuota",
      "https://daily-cloudcode-pa.googleapis.com/v1internal:retrieveUserQuota",
    ]);
  });

  it("reports a forbidden quota endpoint without asking for reauth", async () => {
    globalThis.fetch = async () => new Response("forbidden", { status: 403 });
    const result = await subscription(subscriptionInput({ accessToken: "access", projectId: "project" }));
    assert.deepEqual(result, { status: "failed", error: "Antigravity subscription unavailable" });
  });

  it("does not discover a project while refreshing usage", async () => {
    globalThis.fetch = async () => {
      throw new Error("quota should not be fetched");
    };
    const result = await subscription(subscriptionInput({ accessToken: "access" }));
    assert.deepEqual(result, {
      status: "failed",
      error: "Antigravity connection is missing projectId; reconnect OAuth",
    });
  });
});

function connection() {
  return {
    connectionId: "c1",
    providerId: "antigravity",
    credentials: { accessToken: "access", projectId: "aicode-consumers", email: "user@example.com" },
  };
}

function statusCode(error: unknown): number | undefined {
  return error && typeof error === "object" && "statusCode" in error && typeof error.statusCode === "number"
    ? error.statusCode
    : undefined;
}

function message(error: unknown): string {
  return error instanceof Error ? error.message : "";
}

function record(value: unknown): Record<string, unknown> {
  assert.ok(value && typeof value === "object" && !Array.isArray(value));
  return value as Record<string, unknown>;
}

function subscriptionInput(credentials: unknown, warnings: string[] = []): SubscriptionInput {
  return { connectionId: "c1", credentials, signal: AbortSignal.timeout(5_000), log: quietLog(warnings) };
}

type OAuthQuotaProvider = Required<Pick<ProviderHandler, "startOAuth" | "exchangeOAuth" | "keepalive" | "subscription">>;

function registeredProvider(): OAuthQuotaProvider {
  let registered: ProviderHandler | undefined;
  plugin.register({ log: quietLog(), registerProvider: (provider) => { registered = provider; } });
  const { startOAuth, exchangeOAuth, keepalive, subscription } = registered ?? {};
  assert.ok(startOAuth && exchangeOAuth && keepalive && subscription, "registered OAuth and quota handlers are required");
  return { startOAuth, exchangeOAuth, keepalive, subscription };
}

async function startTestOAuth(provider: OAuthQuotaProvider, credentials: unknown) {
  const started = await provider.startOAuth({
    connectionId: "c1",
    credentials,
    callbackUrl: "http://127.0.0.1:4317/api/admin/oauth/callback?state=test-state",
  });
  if (started.type !== "authorization_url") throw new Error("expected authorization URL response");
  return started;
}

function tokenResponse(input: Parameters<typeof fetch>[0], payload: Record<string, unknown>): Response {
  const url = String(input);
  if (url === "https://oauth2.googleapis.com/token") return Response.json(payload);
  if (url.startsWith("https://www.googleapis.com/oauth2/v1/userinfo")) return Response.json({ email: "test@example.com" });
  if (url.includes("loadCodeAssist")) return Response.json({ cloudaicompanionProject: "project", currentTier: { id: "free-tier" } });
  return new Response(null, { status: 404 });
}

function expiredCredentials() {
  return { accessToken: "expired", refreshToken: "refresh", projectId: "project", expiresAt: "2000-01-01T00:00:00.000Z" };
}

function keepaliveInput(credentials: unknown): KeepaliveInput {
  return { connectionId: "c1", credentials, reason: "timer", signal: AbortSignal.timeout(5_000), log: quietLog() };
}

function quietLog(warnings: string[] = []): PluginLogger {
  const log = {
    debug() {},
    info() {},
    warn(fieldsOrMessage: PluginLogFields | string, message?: string) {
      warnings.push(typeof fieldsOrMessage === "string" ? fieldsOrMessage : message ?? "");
    },
    error() {},
    child() {
      return log;
    },
  };
  return log as PluginLogger;
}
