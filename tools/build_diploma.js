// Generates Diplom_2026.docx from markdown chapter sources in
// docs/diploma/chapters/ following the same formatting rules as
// build_kursovaya.js (KFU «Памятка по оформлению ВКР»):
//   * A4, margins L=30/R=15/T=20/B=20 mm
//   * Times New Roman 14, line spacing 1.5
//   * First-line indent 1.25 cm
//   * Page numbers bottom-centre, no number on title page
//   * Headings centred uppercase, no period
//   * References per ГОСТ 7.1-2003
//
// Workflow:
//   1. Each thesis section is authored as markdown in
//      docs/diploma/chapters/01-introduction.md .. 10-appendices.md
//   2. This script parses markdown headings (#, ##, ###), inline **bold**,
//      lists (— / - / * / 1.), pipe tables, and PNG figures into docx-js
//   3. Title page + table of contents follow KFU «Памятка по оформлению ВКР»
//   4. Run `node tools/build_diploma.js` to regenerate Diplom_2026.docx

const fs = require('fs');
const path = require('path');
const docx = require('/opt/homebrew/lib/node_modules/docx');
const {
  Document, Packer, Paragraph, TextRun, ImageRun,
  Table, TableRow, TableCell,
  AlignmentType, NumberFormat, PageNumber,
  Footer, HeadingLevel, PageBreak,
  TabStopType, LeaderType,
  BorderStyle, WidthType, ShadingType, VerticalAlign,
} = docx;

// ── Page geometry (same as kursovaya — KFU GOST) ──────────────────
const PAGE = { width: 11906, height: 16838 };
const MARGIN = { top: 1134, right: 850, bottom: 1134, left: 1701, header: 720, footer: 720 };
const FONT = 'Times New Roman';
const SZ_BODY = 28; // 14pt
const LINE = { line: 360, lineRule: 'auto' };
const LINE_SINGLE = { line: 240, lineRule: 'auto' };
const INDENT = 708; // 1.25 cm

// ── Body paragraph helpers (same set as kursovaya) ────────────────
function parseInlineRuns(text, { size = SZ_BODY, baseBold = false } = {}) {
  // Parse **bold** and strip markdown backticks cleanly for academic Word output.
  const cleaned = text.replace(/`([^`]+)`/g, '$1');
  const parts = cleaned.split(/(\*\*[^*]+\*\*)/g).filter(Boolean);
  return parts.map(part => {
    const isBold = baseBold || (part.startsWith('**') && part.endsWith('**') && part.length > 4);
    const content = (part.startsWith('**') && part.endsWith('**') && part.length > 4)
      ? part.slice(2, -2)
      : part;
    return new TextRun({ text: content, font: FONT, size, bold: isBold });
  });
}

function pBody(text, opts = {}) {
  return new Paragraph({
    spacing: { ...LINE, before: 0, after: 0 },
    indent: opts.noIndent ? undefined : { firstLine: INDENT },
    alignment: opts.align || AlignmentType.JUSTIFIED,
    children: parseInlineRuns(text, { size: SZ_BODY, baseBold: !!opts.bold }),
  });
}

function makeFigureParagraphs(caption, relPath, chapterDir) {
  const imgPath = path.resolve(chapterDir, relPath);
  if (!fs.existsSync(imgPath)) {
    return [pBody(`[Рисунок недоступен: ${caption}]`, { align: AlignmentType.CENTER, noIndent: true })];
  }
  const data = fs.readFileSync(imgPath);
  // Read PNG width/height from IHDR chunk (bytes 16..24) to preserve aspect ratio.
  let imgW = 600;
  let imgH = 270;
  if (data.length >= 24 && data.toString('ascii', 1, 4) === 'PNG') {
    const pxW = data.readUInt32BE(16);
    const pxH = data.readUInt32BE(20);
    if (pxW > 0 && pxH > 0) {
      imgW = 600;
      imgH = Math.round((600 * pxH) / pxW);
    }
  }
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 180, after: 80 },
      children: [
        new ImageRun({
          type: 'png',
          data,
          transformation: { width: imgW, height: imgH },
        }),
      ],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { ...LINE_SINGLE, before: 0, after: 180 },
      children: [new TextRun({ text: caption, font: FONT, size: 24, italics: true })],
    }),
  ];
}

function pStructural(text, { firstSection = false } = {}) {
  return new Paragraph({
    spacing: { ...LINE, before: 0, after: 240 },
    alignment: AlignmentType.CENTER,
    pageBreakBefore: !firstSection,
    children: [
      new TextRun({ text, font: FONT, size: SZ_BODY, bold: true, allCaps: true }),
    ],
  });
}

function pTOC(label, page, { indent = 0, bold = false } = {}) {
  return new Paragraph({
    spacing: { ...LINE, before: 0, after: 0 },
    indent: { left: indent },
    tabStops: [{
      type: TabStopType.RIGHT,
      position: 9356,
      leader: LeaderType.DOT,
    }],
    children: [
      new TextRun({ text: `${label}\t${page}`, font: FONT, size: SZ_BODY, bold }),
    ],
  });
}

function pageFooter() {
  return new Footer({
    children: [
      new Paragraph({
        alignment: AlignmentType.CENTER,
        children: [
          new TextRun({
            font: FONT, size: SZ_BODY,
            children: [PageNumber.CURRENT],
          }),
        ],
      }),
    ],
  });
}

// ── Minimal markdown → Paragraphs converter ──────────────────────
//
// Supports:
//   "## ..." → centered uppercase structural heading
//   "### ..." → bold left-aligned section heading
//   "— ..." or "- ..." → dash list
//   "1. ..." → numbered list
//   "" (blank) → paragraph break
//   anything else → body paragraph (justified, first-line indent)
//
// Markdown-bold (**text**) is parsed into runs with bold=true; the
// rest is plain text. Code fences ``` are skipped (not used in our
// chapter drafts).

// Render a markdown-style pipe table into a docx Table.
function makeMarkdownTable(headerCells, dataRows) {
  // Use full content width (9356 DXA = 165 mm) split equally.
  const totalW = 9356;
  const nCols = headerCells.length;
  const colW = Math.floor(totalW / nCols);
  const widths = Array(nCols).fill(colW);
  // Adjust last to make sum exactly totalW.
  widths[nCols - 1] = totalW - colW * (nCols - 1);

  const border = { style: BorderStyle.SINGLE, size: 4, color: '000000' };
  const borders = { top: border, bottom: border, left: border, right: border };
  const cellFontSize = nCols >= 7 ? 20 : 24; // 10pt for wide tables, 12pt otherwise

  function makeCell(text, opts = {}) {
    const cleaned = text.replace(/`([^`]+)`/g, '$1');
    const isBold = !!opts.bold || /^\*\*.*\*\*$/.test(cleaned.trim());
    return new TableCell({
      borders,
      width: { size: opts.width, type: WidthType.DXA },
      margins: { top: 60, bottom: 60, left: 70, right: 70 },
      verticalAlign: VerticalAlign.CENTER,
      children: [new Paragraph({
        alignment: opts.bold ? AlignmentType.CENTER : AlignmentType.LEFT,
        spacing: { ...LINE_SINGLE, before: 0, after: 0 },
        children: [new TextRun({
          text: cleaned.replace(/\*\*/g, ''),
          font: FONT, size: cellFontSize,
          bold: isBold,
        })],
      })],
    });
  }

  const rows = [];
  rows.push(new TableRow({
    tableHeader: true,
    cantSplit: true,
    children: headerCells.map((c, i) =>
      makeCell(c.trim(), { width: widths[i], bold: true }),
    ),
  }));
  for (const row of dataRows) {
    rows.push(new TableRow({
      cantSplit: true,
      children: row.map((c, i) => makeCell(c.trim(), { width: widths[i] })),
    }));
  }

  return new Table({
    width: { size: totalW, type: WidthType.DXA },
    columnWidths: widths,
    rows,
  });
}

function parseChapterMarkdown(md, chapterDir) {
  const lines = md.split('\n');
  const paras = [];
  let buffer = [];
  let pendingList = null;     // { prefix, hanging, parts: [] }
  let inCode = false;
  let tableHeader = null;     // array of header cell strings
  let tableSeparator = false; // true when we've consumed the |---| line
  let tableRows = [];         // array of arrays

  function flushBuffer() {
    if (buffer.length === 0) return;
    const text = buffer.join(' ').trim();
    buffer = [];
    if (!text) return;
    paras.push(pBody(text));
  }

  function flushList() {
    if (pendingList == null) return;
    const text = pendingList.parts.join(' ').trim();
    const { prefix, hanging } = pendingList;
    pendingList = null;
    if (!text) return;
    paras.push(new Paragraph({
      spacing: { ...LINE, before: 0, after: 0 },
      indent: { left: INDENT, hanging },
      alignment: AlignmentType.JUSTIFIED,
      children: parseInlineRuns(prefix + text, { size: SZ_BODY }),
    }));
  }

  function flushTable() {
    if (tableHeader == null) return;
    if (tableRows.length > 0 || tableSeparator) {
      paras.push(makeMarkdownTable(tableHeader, tableRows));
      // Add a blank paragraph after table for spacing.
      paras.push(new Paragraph({
        spacing: { ...LINE, before: 60, after: 60 },
        children: [new TextRun({ text: '', font: FONT, size: SZ_BODY })],
      }));
    }
    tableHeader = null;
    tableSeparator = false;
    tableRows = [];
  }

  for (const raw of lines) {
    const line = raw.trim();

    // Code fences — skip until closed (we don't render code in body)
    if (line.startsWith('```')) {
      flushBuffer();
      flushList();
      flushTable();
      inCode = !inCode;
      continue;
    }
    if (inCode) continue;

    // Horizontal rule (---) — skip visual markdown divider
    if (/^-{3,}$/.test(line)) {
      flushBuffer();
      flushList();
      flushTable();
      continue;
    }

    // Markdown pipe-table: lines start and end with '|'.
    if (line.startsWith('|') && line.endsWith('|') && line.length >= 3) {
      flushBuffer();
      flushList();
      const cells = line.slice(1, -1).split('|');
      // Detect separator row like |---|---|
      const isSeparator = cells.every(c => /^[\s:]*-+[\s:]*$/.test(c));
      if (tableHeader == null) {
        tableHeader = cells;
      } else if (isSeparator) {
        tableSeparator = true;
      } else {
        tableRows.push(cells);
      }
      continue;
    } else if (tableHeader != null) {
      // Just exited a table block.
      flushTable();
    }

    // Blank line → paragraph / list break
    if (!line) {
      flushBuffer();
      flushList();
      continue;
    }

    // Markdown image: ![Caption](relative/path.png)
    const imgMatch = line.match(/^!\[([^\]]*)\]\(([^)]+)\)$/);
    if (imgMatch) {
      flushBuffer();
      flushList();
      flushTable();
      paras.push(...makeFigureParagraphs(imgMatch[1], imgMatch[2], chapterDir));
      continue;
    }

    // Chapter-level # Heading (H1) → centered uppercase with page break
    if (line.startsWith('# ')) {
      flushBuffer();
      flushList();
      flushTable();
      const h1 = line.slice(2).replace(/`([^`]+)`/g, '$1').replace(/\*\*/g, '');
      paras.push(pStructural(h1.toUpperCase()));
      continue;
    }

    // Headings
    if (line.startsWith('## ')) {
      flushBuffer();
      flushList();
      flushTable();
      const title = line.slice(3).replace(/`([^`]+)`/g, '$1').replace(/\*\*/g, '');
      const breakAppendix = /^Приложение\s+[БВГДЕ]/u.test(title);
      paras.push(new Paragraph({
        spacing: { ...LINE, before: breakAppendix ? 0 : 280, after: 140 },
        alignment: AlignmentType.CENTER,
        pageBreakBefore: breakAppendix,
        children: [
          new TextRun({ text: title, font: FONT, size: SZ_BODY, bold: true }),
        ],
      }));
      continue;
    }
    if (line.startsWith('### ')) {
      flushBuffer();
      flushList();
      flushTable();
      const title = line.slice(4).replace(/`([^`]+)`/g, '$1').replace(/\*\*/g, '');
      paras.push(new Paragraph({
        spacing: { ...LINE, before: 240, after: 120 },
        indent: { firstLine: INDENT },
        children: [
          new TextRun({ text: title, font: FONT, size: SZ_BODY, bold: true }),
        ],
      }));
      continue;
    }

    // Dash / hyphen list
    if (line.startsWith('— ') || line.startsWith('- ') || line.startsWith('* ')) {
      flushBuffer();
      flushList();
      pendingList = { prefix: '— ', hanging: 284, parts: [line.slice(2)] };
      continue;
    }

    // Numbered list (1. 2. ...)
    const numMatch = line.match(/^(\d+)\.\s+(.*)/);
    if (numMatch) {
      flushBuffer();
      flushList();
      pendingList = { prefix: `${numMatch[1]}. `, hanging: 360, parts: [numMatch[2]] };
      continue;
    }

    // Strip leading "> ..." quote marker (used for editorial notes)
    if (line.startsWith('> ')) {
      flushBuffer();
      flushList();
      // Skip — these are draft annotations, not part of the thesis
      continue;
    }

    // Continuation of multi-line list item
    if (pendingList != null) {
      pendingList.parts.push(line);
      continue;
    }

    // Default: collect into paragraph buffer
    buffer.push(line);
  }
  flushBuffer();
  flushList();
  flushTable();
  return paras;
}

function loadChapter(chapterFile) {
  const fp = path.join(__dirname, '..', 'docs', 'diploma', 'chapters', chapterFile);
  if (!fs.existsSync(fp)) {
    console.warn(`[build_diploma] missing chapter: ${chapterFile} — skipping`);
    return [];
  }
  const md = fs.readFileSync(fp, 'utf-8');
  return parseChapterMarkdown(md, path.dirname(fp));
}

// ──────────────────────────────────────────────────────────────────
// CONTENT: title page + TOC + chapters
// ──────────────────────────────────────────────────────────────────

const titlePage = [
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { ...LINE_SINGLE, before: 0, after: 0 },
    children: [new TextRun({ text: 'МИНИСТЕРСТВО НАУКИ И ВЫСШЕГО ОБРАЗОВАНИЯ РОССИЙСКОЙ ФЕДЕРАЦИИ', font: FONT, size: SZ_BODY, bold: true })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { ...LINE_SINGLE, before: 60, after: 240 },
    children: [new TextRun({ text: '«Казанский (Приволжский) федеральный университет»', font: FONT, size: SZ_BODY, bold: true })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { ...LINE_SINGLE, before: 0, after: 0 },
    children: [new TextRun({ text: 'ИНСТИТУТ ВЫЧИСЛИТЕЛЬНОЙ МАТЕМАТИКИ И ИНФОРМАЦИОННЫХ ТЕХНОЛОГИЙ', font: FONT, size: SZ_BODY, bold: true })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { ...LINE_SINGLE, before: 60, after: 480 },
    children: [new TextRun({ text: 'КАФЕДРА ТЕОРЕТИЧЕСКОЙ КИБЕРНЕТИКИ', font: FONT, size: SZ_BODY, bold: true })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { ...LINE, before: 0, after: 480 },
    children: [new TextRun({ text: 'Специальность (направление): 01.03.02 — Прикладная математика и информатика', font: FONT, size: SZ_BODY })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { ...LINE, before: 0, after: 240 },
    children: [new TextRun({ text: 'ВЫПУСКНАЯ КВАЛИФИКАЦИОННАЯ РАБОТА', font: FONT, size: 32, bold: true })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { ...LINE, before: 0, after: 720 },
    children: [new TextRun({
      text: 'Многомасштабное прогнозирование финансовых временных рядов: ансамблевые методы с автоматической детекцией концептуального дрейфа',
      font: FONT, size: SZ_BODY, bold: true,
    })],
  }),
  new Paragraph({
    spacing: { ...LINE, before: 0, after: 0 },
    children: [new TextRun({ text: 'Работа завершена:', font: FONT, size: SZ_BODY })],
  }),
  new Paragraph({
    spacing: { ...LINE, before: 0, after: 0 },
    children: [new TextRun({ text: 'Студент гр. 09-313', font: FONT, size: SZ_BODY })],
  }),
  new Paragraph({
    spacing: { ...LINE, before: 0, after: 240 },
    children: [new TextRun({ text: '«___»_________ 20__ г.   _______________   Н. С. Староверов', font: FONT, size: SZ_BODY })],
  }),
  new Paragraph({
    spacing: { ...LINE, before: 240, after: 0 },
    children: [new TextRun({ text: 'Работа допущена к защите:', font: FONT, size: SZ_BODY })],
  }),
  new Paragraph({
    spacing: { ...LINE, before: 0, after: 0 },
    children: [new TextRun({ text: 'Научный руководитель,', font: FONT, size: SZ_BODY })],
  }),
  new Paragraph({
    spacing: { ...LINE, before: 0, after: 0 },
    children: [new TextRun({ text: 'доцент кафедры теоретической кибернетики', font: FONT, size: SZ_BODY })],
  }),
  new Paragraph({
    spacing: { ...LINE, before: 0, after: 240 },
    children: [new TextRun({ text: '«___»_________ 20__ г.   _______________   А. Ф. Гайнутдинова', font: FONT, size: SZ_BODY })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { ...LINE, before: 720, after: 0 },
    children: [new TextRun({ text: 'Казань — 2027', font: FONT, size: SZ_BODY })],
  }),
];

const body = [];

// Table of contents (exact page numbers verified via LibreOffice Writer PDF export)
body.push(pStructural('ОГЛАВЛЕНИЕ', { firstSection: true }));
body.push(pTOC('ВВЕДЕНИЕ', '3'));
body.push(pTOC('ГЛАВА 1. ТЕОРЕТИЧЕСКИЕ ОСНОВЫ ПРОГНОЗИРОВАНИЯ', '10'));
body.push(pTOC('ГЛАВА 2. АРХИТЕКТУРА ВЕБ-СЕРВИСА (ДНЕВНОЙ ГОРИЗОНТ)', '25'));
body.push(pTOC('ГЛАВА 3. РЕАЛИЗАЦИЯ И ЭКСПЕРИМЕНТЫ НА ДНЕВНОМ ГОРИЗОНТЕ', '31'));
body.push(pTOC('ГЛАВА 4. АРХИТЕКТУРА ВЫСОКОЧАСТОТНОГО СЛАЙСА', '42'));
body.push(pTOC('ГЛАВА 5. ЭМПИРИЧЕСКОЕ ИССЛЕДОВАНИЕ ВЫСОКОЧАСТОТНОГО СЛАЙСА', '48'));
body.push(pTOC('ГЛАВА 6. ДЕТЕКЦИЯ ДРЕЙФА РАСПРЕДЕЛЕНИЙ И АДАПТИВНОЕ УПРАВЛЕНИЕ', '62'));
body.push(pTOC('ЗАКЛЮЧЕНИЕ', '68'));
body.push(pTOC('СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ', '74'));
body.push(pTOC('ПРИЛОЖЕНИЯ', '79'));

// Complete thesis chapters in KFU order
const chapters = [
  '01-introduction.md',
  '02-theory.md',
  '03-daily-architecture.md',
  '04-daily-experiments.md',
  '05-hft-architecture.md',
  '06-hft-experiments.md',
  '07-drift-detection.md',
  '08-conclusion.md',
  '09-references.md',
  '10-appendices.md',
];

for (const ch of chapters) {
  const paras = loadChapter(ch);
  if (paras.length === 0) continue;
  // Force page break between chapters
  body.push(...paras);
}

// ──────────────────────────────────────────────────────────────────
// Build the document
// ──────────────────────────────────────────────────────────────────

const doc = new Document({
  creator: 'Староверов Н.С.',
  title: 'ВКР — Многомасштабное прогнозирование финансовых временных рядов',
  styles: {
    default: { document: { run: { font: FONT, size: SZ_BODY } } },
  },
  sections: [
    {
      properties: { page: { size: PAGE, margin: MARGIN } },
      children: titlePage,
    },
    {
      properties: {
        page: {
          size: PAGE,
          margin: MARGIN,
          pageNumbers: { start: 2, formatType: NumberFormat.DECIMAL },
        },
      },
      footers: { default: pageFooter() },
      children: body,
    },
  ],
});

Packer.toBuffer(doc).then(buf => {
  const out = path.join(__dirname, '..', 'docs', 'diploma', 'Diplom_2026.docx');
  fs.writeFileSync(out, buf);
  console.log('wrote', out, '(' + buf.length + ' bytes)');
});
