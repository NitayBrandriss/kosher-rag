import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";

const frontendRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const srcDir = path.resolve(frontendRoot, "..", "data", "pages");
const outDir = path.join(frontendRoot, "public", "pages");

fs.mkdirSync(outDir, { recursive: true });

const files = fs
  .readdirSync(srcDir)
  .filter((name) => /^page_\d{3}\.png$/.test(name))
  .sort();

for (const name of files) {
  const outPath = path.join(outDir, name.replace(/\.png$/, ".webp"));
  await sharp(path.join(srcDir, name)).webp({ quality: 72 }).toFile(outPath);
}

console.log(`wrote ${files.length} web images to ${outDir}`);
