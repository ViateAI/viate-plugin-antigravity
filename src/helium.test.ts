import assert from "node:assert/strict";
import { afterEach, describe, it } from "node:test";
import { chatCompletions, listModels, responses } from "./index.js";
import {
  buildAntigravityEnvelope,
  collapseAntigravityModels,
  resolveAntigravityWireModel,
} from "./translate.js";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

function connection() {
  return {
    connectionId: "c-helium",
    providerId: "antigravity",
    credentials: { accessToken: "access", projectId: "aicode-consumers", email: "user@example.com" },
  };
}

describe("gemini-helium catalog folding and modalities", () => {
  it("collapses gemini-helium thinking-suffix variants into a single logical model", () => {
    const listed = collapseAntigravityModels([
      { id: "gemini-helium-low", name: "Gemini Helium (Low)" },
      { id: "gemini-helium-medium", name: "Gemini Helium (Medium)" },
      { id: "gemini-helium-high", name: "Gemini Helium (High)" },
      { id: "gemini-helium-xhigh", name: "Gemini Helium (XHigh)" },
    ]);
    assert.deepEqual(listed, [{ id: "gemini-helium", name: "Gemini Helium" }]);
  });

  it("declares text and image input modalities for folded and bare gemini-helium", async () => {
    globalThis.fetch = async () => Response.json({
      models: {
        "gemini-helium-low": { displayName: "Gemini Helium (Low)" },
        "gemini-helium-medium": { displayName: "Gemini Helium (Medium)" },
        "gemini-helium-high": { displayName: "Gemini Helium (High)" },
        "gemini-helium-xhigh": { displayName: "Gemini Helium (XHigh)" },
        "gemini-4-argon-low": { displayName: "Gemini 4 Argon (Low)" },
      },
    });
    const folded = await listModels({ headers: {} }, connection());
    assert.deepEqual(folded.data.map((model) => model.id), [
      "gemini-helium",
      "gemini-4-argon",
      "gemini-3.1-flash-image",
    ]);
    assert.equal(folded.data[0]?.name, "Gemini Helium");
    assert.deepEqual(
      (folded.data[0] as { input_modalities?: readonly string[] }).input_modalities,
      ["text", "image"],
    );
    assert.equal(
      (folded.data[1] as { input_modalities?: readonly string[] }).input_modalities,
      undefined,
    );

    globalThis.fetch = async () => Response.json({
      models: {
        "gemini-helium": { displayName: "Gemini Helium" },
      },
    });
    const bare = await listModels({ headers: {} }, connection());
    assert.deepEqual(
      (bare.data[0] as { input_modalities?: readonly string[] }).input_modalities,
      ["text", "image"],
    );
  });
});

describe("gemini-helium thinking tier mapping", () => {
  it("maps default, four tiers, extra-high normalization, and suffix overrides", () => {
    assert.equal(resolveAntigravityWireModel("gemini-helium"), "gemini-helium-low");
    assert.equal(resolveAntigravityWireModel("gemini-helium", "low"), "gemini-helium-low");
    assert.equal(resolveAntigravityWireModel("gemini-helium", "medium"), "gemini-helium-medium");
    assert.equal(resolveAntigravityWireModel("gemini-helium", "high"), "gemini-helium-high");
    assert.equal(resolveAntigravityWireModel("gemini-helium", "xhigh"), "gemini-helium-xhigh");
    assert.equal(resolveAntigravityWireModel("gemini-helium", "extra-high"), "gemini-helium-xhigh");
    assert.equal(resolveAntigravityWireModel("gemini-helium-high"), "gemini-helium-high");
    assert.equal(resolveAntigravityWireModel("gemini-helium-high", "xhigh"), "gemini-helium-xhigh");
    assert.equal(resolveAntigravityWireModel("gemini-helium-extra-high"), "gemini-helium-xhigh");
    assert.equal(
      buildAntigravityEnvelope({
        model: "gemini-helium",
        reasoning_effort: "extra-high",
        messages: [{ role: "user", content: "hi" }],
      }, "project", "session").model,
      "gemini-helium-xhigh",
    );
    assert.equal(
      buildAntigravityEnvelope({
        model: "gemini-helium-medium",
        messages: [{ role: "user", content: "hi" }],
      }, "project", "session").model,
      "gemini-helium-medium",
    );
  });

  it("rejects minimal reasoning effort with 400 and does not call upstream", async () => {
    assert.throws(
      () => resolveAntigravityWireModel("gemini-helium", "minimal"),
      (error: unknown) => {
        assert.equal(statusCode(error), 400);
        assert.match(errorMessage(error), /minimal/);
        assert.match(errorMessage(error), /gemini-helium/);
        assert.match(errorMessage(error), /low, medium, high, xhigh/);
        return true;
      },
    );
    assert.throws(
      () => buildAntigravityEnvelope({
        model: "gemini-helium",
        reasoning_effort: "minimal",
        messages: [{ role: "user", content: "hi" }],
      }, "project", "session"),
      (error: unknown) => statusCode(error) === 400,
    );

    let called = false;
    globalThis.fetch = async () => {
      called = true;
      return new Response("unexpected", { status: 500 });
    };
    const chatRes = await chatCompletions({
      body: { model: "gemini-helium", reasoning_effort: "minimal", messages: [{ role: "user", content: "hi" }] },
      headers: {},
    }, connection());
    assert.equal(chatRes.status, 400);
    const chatBody = await new Response(chatRes.body).json() as { error?: { message?: string; type?: string } };
    assert.equal(chatBody.error?.type, "invalid_request_error");
    assert.match(chatBody.error?.message ?? "", /minimal/);
    const respRes = await responses({
      body: { model: "gemini-helium", input: "hi", reasoning: { effort: "minimal" } },
      headers: {},
    }, connection());
    assert.equal(respRes.status, 400);
    const respBody = await new Response(respRes.body).json() as { error?: { message?: string; type?: string } };
    assert.equal(respBody.error?.type, "invalid_request_error");
    assert.match(respBody.error?.message ?? "", /minimal/);
    assert.equal(called, false);
  });

  it("forwards chatCompletions and responses with mapped upstream wire models", async () => {
    let seenModel = "";
    globalThis.fetch = async (_input, init) => {
      seenModel = String((JSON.parse(String(init?.body)) as Record<string, unknown>).model);
      return Response.json({
        response: {
          candidates: [{ finishReason: "STOP", content: { parts: [{ text: "ok" }] } }],
        },
      });
    };

    const chat = await chatCompletions({
      body: { model: "gemini-helium", reasoning_effort: "xhigh", messages: [{ role: "user", content: "hi" }] },
      headers: {},
    }, connection());
    assert.equal(chat.status, 200);
    assert.equal(chat.upstreamModel, "gemini-helium-xhigh");
    assert.equal(seenModel, "gemini-helium-xhigh");

    const resp = await responses({
      body: { model: "gemini-helium", input: "hi", reasoning: { effort: "medium" } },
      headers: {},
    }, connection());
    assert.equal(resp.status, 200);
    assert.equal(resp.upstreamModel, "gemini-helium-medium");
    assert.equal(seenModel, "gemini-helium-medium");
  });
});

function statusCode(error: unknown): number | undefined {
  return error && typeof error === "object" && "statusCode" in error && typeof error.statusCode === "number"
    ? error.statusCode
    : undefined;
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "";
}
