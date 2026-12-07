import { readFileSync } from "node:fs";
import { mkdir, mkdtemp, rename, rm, rmdir } from "node:fs/promises";
import { createRequire } from "node:module";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const dependencyRoot = process.env.FEATPROP_SPREADSHEET_DEPS ??
  resolve(homedir(), ".cache/codex-runtimes/codex-primary-runtime/dependencies/node");
const requireSpreadsheet = createRequire(resolve(dependencyRoot, "package.json"));
const artifactTool = requireSpreadsheet.resolve("@oai/artifact-tool");
const { SpreadsheetFile, Workbook } = await import(pathToFileURL(artifactTool).href);

const groups = JSON.parse(readFileSync(0, "utf8"));
const outputPath = resolve(process.argv[2]);
const rows = groups.flatMap(({ name, rgb, face_ids }) =>
  face_ids.map((faceId) => [name, faceId, rgb?.join(",") ?? ""]));

const workbook = Workbook.create();
const sheet = workbook.worksheets.add("面颜色分类");
sheet.showGridLines = false;
sheet.getRangeByIndexes(0, 0, rows.length + 1, 3).values = [
  ["特征名", "面号", "STEP 原色 RGB"],
  ...rows,
];
sheet.getRangeByIndexes(0, 0, rows.length + 1, 3).format = {
  font: { name: "Microsoft YaHei", size: 11, color: "#151515" },
  verticalAlignment: "center",
  rowHeight: 21,
};
sheet.getRange("A1:C1").format = {
  fill: "#243447",
  font: { name: "Microsoft YaHei", size: 11, bold: true, color: "#FFFFFF" },
  verticalAlignment: "center",
  rowHeight: 26,
};
sheet.getRange("A:A").format.columnWidth = 24;
sheet.getRange("B:B").format.columnWidth = 11;
sheet.getRange("C:C").format.columnWidth = 20;
sheet.getRangeByIndexes(1, 1, rows.length, 1).setNumberFormat("0");
sheet.getRangeByIndexes(0, 1, rows.length + 1, 2).format.horizontalAlignment = "center";
sheet.freezePanes.freezeRows(1);

let rowIndex = 1;
for (const { rgb, face_ids } of groups) {
  const range = sheet.getRangeByIndexes(rowIndex, 0, face_ids.length, 3);
  if (rgb) {
    const hex = rgb.map((value) => value.toString(16).padStart(2, "0")).join("");
    range.format.fill = "#" + hex;
    const [red, green, blue] = rgb.map((value) => {
      const channel = value / 255;
      return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
    });
    const brightness = 0.2126 * red + 0.7152 * green + 0.0722 * blue;
    range.format.font.color = brightness > 0.179 ? "#000000" : "#FFFFFF";
  }
  rowIndex += face_ids.length;
}

workbook.recalculate();
await mkdir(dirname(outputPath), { recursive: true });
const output = await SpreadsheetFile.exportXlsx(workbook);
const stagingDir = await mkdtemp(join(dirname(outputPath), ".face-colors-"));
const stagedFile = join(stagingDir, "face-colors.xlsx");
try {
  await output.save(stagedFile);
  await rename(stagedFile, outputPath);
} finally {
  await rm(stagedFile, { force: true });
  await rm(stagedFile + ".inspect.ndjson", { force: true });
  await rmdir(stagingDir);
}
