import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";

const frontendRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const srcDir = path.resolve(frontendRoot, "..", "data", "pages");
const outDir = path.join(frontendRoot, "public", "pages");
const expected = 140;

function committedWebpCount() {
  if (!fs.existsSync(outDir)) {
    return 0;
  }
  return fs.readdirSync(outDir).filter((name) => /^page_\d{3}\.webp$/.test(name)).length;
}

fs.mkdirSync(outDir, { recursive: true });

if (!fs.existsSync(srcDir)) {
  const existing = committedWebpCount();
  if (existing >= expected) {
    console.log(`source PNGs not found; using ${existing} committed web images`);
    process.exit(0);
  }
  throw new Error(`missing ${srcDir} and only found ${existing} web images`);
}

const files = fs
  .readdirSync(srcDir)
  .filter((name) => /^page_\d{3}\.png$/.test(name))
  .sort();

for (const name of files) {
  const outPath = path.join(outDir, name.replace(/\.png$/, ".webp"));
  await sharp(path.join(srcDir, name)).webp({ quality: 72 }).toFile(outPath);
}

console.log(`wrote ${files.length} web images to ${outDir}`);
