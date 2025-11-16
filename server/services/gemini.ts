import { GoogleGenAI } from "@google/genai";
import type { SafetyAnalysis } from "@shared/schema";

// Lazy initialize Gemini client after env is loaded
function getAiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY || "";
  if (!apiKey) {
    throw new Error("Gemini API key is not configured. Please set GEMINI_API_KEY environment variable.");
  }
  return new GoogleGenAI({ apiKey });
}

function isTransientError(err: unknown): boolean {
  const e = err as any;
  const msg = typeof e?.message === "string" ? e.message.toLowerCase() : "";
  const status = e?.status || e?.code || e?.error?.code;
  return (
    status === 429 ||
    status === 500 ||
    status === 502 ||
    status === 503 ||
    status === 504 ||
    msg.includes("overloaded") ||
    msg.includes("unavailable") ||
    msg.includes("timeout") ||
    msg.includes("try again later")
  );
}

function sleep(ms: number) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export async function analyzeSafetyImage(imageBuffer: Buffer): Promise<SafetyAnalysis> {
  try {
    if (!process.env.GEMINI_API_KEY) {
      throw new Error("Gemini API key is not configured. Please set GEMINI_API_KEY environment variable.");
    }

    const systemPrompt = `You are a workplace safety AI specialist analyzing worker selfies for fitness for duty assessment. 

Your task is to evaluate whether a worker appears to be under the influence of alcohol or substances that would make them unsafe to work.

Analyze the image for the following safety indicators:
1. Eye Movement & Focus - Look for bloodshot eyes, unusual dilation, difficulty focusing, or glazed appearance
2. Facial Expression - Check for signs of confusion, disorientation, or altered mental state
3. Head Position - Assess stability, ability to hold head steady, signs of swaying or instability  
4. Skin Color Analysis - Look for flushing, pallor, or other color changes that might indicate impairment

Provide a comprehensive safety assessment with:
- Overall status: "passed" or "flagged" 
- Confidence score (0-100)
- Individual criteria scores and status
- List of any detected issues
- Risk level assessment
- Recommendations

Be thorough but fair in your assessment. Only flag cases where there are clear indicators of potential impairment that could affect workplace safety.

Respond with JSON in this exact format:
{
  "overallStatus": "passed" or "flagged",
  "confidence": number between 0-100,
  "criteria": {
    "eyeMovement": {"score": number, "status": "normal" or "abnormal"},
    "facialExpression": {"score": number, "status": "normal" or "abnormal"}, 
    "headPosition": {"score": number, "status": "stable" or "unstable"},
    "skinColor": {"score": number, "status": "normal" or "abnormal"}
  },
  "detectedIssues": ["list of specific issues found"],
  "riskLevel": "low", "medium", or "high",
  "recommendations": ["list of recommendations"]
}`;

    const contents = [
      {
        inlineData: {
          data: imageBuffer.toString("base64"),
          mimeType: "image/jpeg",
        },
      },
      "Analyze this worker selfie for workplace safety compliance and fitness for duty assessment.",
    ];

    // Retry with exponential backoff for transient errors (e.g., 503 overloaded)
    let lastErr: unknown;
    const preferredModel = process.env.GEMINI_MODEL || "gemini-2.5-pro";
    const fallbackModel = process.env.GEMINI_FALLBACK_MODEL || "gemini-2.5-flash";
    for (let attempt = 1; attempt <= 3; attempt++) {
      try {
        const modelToUse = attempt === 3 ? fallbackModel : preferredModel;
        const response = await getAiClient().models.generateContent({
          model: modelToUse,
          config: {
            systemInstruction: systemPrompt,
            responseMimeType: "application/json",
            responseSchema: {
              type: "object",
              properties: {
                overallStatus: { 
                  type: "string",
                  enum: ["passed", "flagged"]
                },
                confidence: { 
                  type: "number",
                  minimum: 0,
                  maximum: 100
                },
                criteria: {
                  type: "object",
                  properties: {
                    eyeMovement: {
                      type: "object",
                      properties: {
                        score: { type: "number" },
                        status: { type: "string", enum: ["normal", "abnormal"] }
                      },
                      required: ["score", "status"]
                    },
                    facialExpression: {
                      type: "object", 
                      properties: {
                        score: { type: "number" },
                        status: { type: "string", enum: ["normal", "abnormal"] }
                      },
                      required: ["score", "status"]
                    },
                    headPosition: {
                      type: "object",
                      properties: {
                        score: { type: "number" },
                        status: { type: "string", enum: ["stable", "unstable"] }
                      },
                      required: ["score", "status"]
                    },
                    skinColor: {
                      type: "object",
                      properties: {
                        score: { type: "number" },
                        status: { type: "string", enum: ["normal", "abnormal"] }
                      },
                      required: ["score", "status"]
                    }
                  },
                  required: ["eyeMovement", "facialExpression", "headPosition", "skinColor"]
                },
                detectedIssues: {
                  type: "array",
                  items: { type: "string" }
                },
                riskLevel: {
                  type: "string",
                  enum: ["low", "medium", "high"]
                },
                recommendations: {
                  type: "array", 
                  items: { type: "string" }
                }
              },
              required: ["overallStatus", "confidence", "criteria", "detectedIssues", "riskLevel", "recommendations"]
            },
          },
          contents: contents,
        });

        const rawJson = response.text;

        if (!rawJson) {
          throw new Error("Empty response from Gemini AI model");
        }

        console.log(`Gemini AI Analysis Result: ${rawJson}`);

        try {
          const analysis: SafetyAnalysis = JSON.parse(rawJson);
          
          // Validate the response structure
          if (!analysis.overallStatus || !analysis.criteria || typeof analysis.confidence !== 'number') {
            throw new Error("Invalid response structure from Gemini AI");
          }

          // Ensure confidence is within valid range
          analysis.confidence = Math.max(0, Math.min(100, analysis.confidence));

          return analysis;
        } catch (parseError) {
          console.error("Failed to parse Gemini AI response:", parseError);
          throw new Error("Invalid JSON response from Gemini AI model");
        }
      } catch (err) {
        lastErr = err;
        if (attempt < 3 && isTransientError(err)) {
          const delay = 500 * Math.pow(3, attempt - 1); // 500ms, 1500ms
          console.warn(`Gemini call failed (attempt ${attempt}). Retrying in ${delay}ms...`, err);
          await sleep(delay);
          continue;
        }
        throw err;
      }
    }

    // Should not reach here
    throw lastErr instanceof Error ? lastErr : new Error("Unknown error during Gemini analysis");
  } catch (error) {
    console.error("Gemini AI analysis failed:", error);
    
    const msg = error instanceof Error ? error.message : String(error);

    // Normalize common error scenarios with clearer messages
    if (msg.toLowerCase().includes("api key")) {
      throw new Error("Gemini API key is invalid or not configured. Please verify GEMINI_API_KEY in your environment.");
    }
    if (msg.toLowerCase().includes("quota")) {
      throw new Error("Gemini API quota exceeded. Please check your API usage limits.");
    }
    if (msg.toLowerCase().includes("permission")) {
      throw new Error("Gemini API permission denied. Please verify your API key has the required permissions.");
    }
    if (isTransientError(error)) {
      const status = (error as any)?.status || 503;
      const reason = (error as any)?.error?.message || msg;
      const overloadMsg = reason || "AI service is temporarily unavailable. Please try again.";
      const e = new Error(`Service temporarily unavailable: ${overloadMsg}`);
      (e as any).status = status;
      throw e;
    }

    // Fallback error for any other issues
    throw new Error(`Workplace safety analysis failed: ${msg}`);
  }
}

// Helper function to validate image format and size
export function validateImageForAnalysis(buffer: Buffer, mimeType?: string): boolean {
  // Check file size (max 10MB)
  if (buffer.length > 10 * 1024 * 1024) {
    throw new Error("Image file too large. Maximum size is 10MB.");
  }

  // Check if it's a supported image format by looking at magic bytes
  const header = buffer.subarray(0, 4);
  const isJPEG = header[0] === 0xFF && header[1] === 0xD8;
  const isPNG = header[0] === 0x89 && header[1] === 0x50 && header[2] === 0x4E && header[3] === 0x47;
  const isWEBP = buffer.subarray(8, 12).toString() === 'WEBP';

  if (!isJPEG && !isPNG && !isWEBP) {
    throw new Error("Unsupported image format. Please use JPEG, PNG, or WebP images.");
  }

  return true;
}
