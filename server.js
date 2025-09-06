import 'dotenv/config';
import express from 'express';
import multer from 'multer';
import cors from 'cors';
import { BedrockRuntimeClient, ConverseCommand } from '@aws-sdk/client-bedrock-runtime';
import path from 'path';
import fs from 'fs';

const app = express();
app.use(cors());
app.use(express.json());
app.use(express.static('public')); // untuk file index.html

const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 8 * 1024 * 1024 } });

const client = new BedrockRuntimeClient({
  region: process.env.AWS_REGION

});
console.log(process.env.AWS_REGION)

// Endpoint health
app.get('/health-check', (_req, res) => res.json({ ok: true }));

// Endpoint utama: identifikasi film dari screenshot
app.post('/identify', upload.single('image'), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: 'No image uploaded' });

    const imgBytes = req.file.buffer;
    const imgFormat = detectImageFormat(req.file);

    const systemPrompt = `You are MovieShot, an expert that identifies movie titles from a single still image.
Rules:
- Consider visual cues (main actors' faces, costumes, props, color grading, framing), famous scenes, and background text.
- Return top 3 candidates with confidence (0-1), year, and short evidence (include timestamp on the evidence).
- If uncertain, say so but still return best-guess candidates.
- If multiple franchises share similar scenes, distinguish by actor face, set design, or color grading
- Output strictly as JSON that matches the response_schema. No extra commentary.`;

    // minta output dalam schema JSON untuk mudah diparse
    const responseSchema = {
      "type": "object",
      "properties": {
        "candidates": {
          "type": "array",
          "items": {
            "type": "object",
            "properties": {
              "title": { "type": "string" },
              "year": { "type": "string" },
              "confidence": { "type": "number" },
              "evidence": { "type": "string" }
            },
            "required": ["title", "confidence"]
          }
        },
        "notes": { "type": "string" }
      },
      "required": ["candidates"]
    };

    // Pesan user + gambar
    const userText = `Identify the movie title from this single screenshot. Return JSON only.`;

    const cmd = new ConverseCommand({
      modelId: process.env.BEDROCK_MODEL_ID,
      // system prompt (supported by Converse API)
      system: [{ text: systemPrompt }],
      // request JSON mode (tool-like) via response schema (Converse API supports schema-guided output)
      // Not all models support strict schema; if not, we still instruct via system prompt.
      inferenceConfig: {
        temperature: 0.2,
        topP: 0.9
      },
      messages: [{
        role: 'user',
        content: [
          { text: userText },
          {
            image: {
              format: imgFormat,
              source: { bytes: imgBytes }
            }
          }
        ]
      }],
      // Some models support "responseFormat": { "json": { "schema": ... } }
      // We'll include it to guide JSON output if available.
      responseFormat: { json: { schema: responseSchema } }
    });

    const resp = await client.send(cmd);
    

    // Ambil text output
    const outputMsg = resp?.output?.message;
    const textBlocks = outputMsg?.content?.filter(c => c.text).map(c => c.text) || [];
    const raw = textBlocks.join('\n').trim();

    // Coba parse JSON; jika gagal, kirim raw
    let parsed;
    try { parsed = JSON.parse(raw); } catch {
      parsed = { candidates: [], notes: 'Model did not return strict JSON', raw };
    }

    res.json(parsed);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: err?.message || 'Server error' });
  }
});

// Jalankan server
const port = process.env.PORT || 3000;
app.listen(port, () => {
  console.log(`FilmShot Finder listening on http://localhost:${port}`);
});

// Util: deteksi format file dari mimetype/ekstensi
function detectImageFormat(file) {
  if (file.mimetype) {
    const m = file.mimetype.toLowerCase();
    if (m.includes('png')) return 'png';
    if (m.includes('jpeg') || m.includes('jpg')) return 'jpeg';
    if (m.includes('webp')) return 'webp';
  }
  const ext = path.extname(file.originalname).toLowerCase();
  if (ext === '.png') return 'png';
  if (ext === '.jpg' || ext === '.jpeg') return 'jpeg';
  if (ext === '.webp') return 'webp';
  // fallback:
  return 'jpeg';
}
