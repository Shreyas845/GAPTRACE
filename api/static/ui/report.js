// Report screen: a preview of the exported Markdown, the export buttons when export is
// allowed, and the refusal message exactly as the API gives it when it is not.
import * as api from "./api.js";
import { plural } from "./ui.js";
import { esc, icon } from "./vocab.js";

/** A small, safe Markdown subset: headings, lists, quotes, bold, inline code, paragraphs. */
function md(text) {
  const inline = (s) => esc(s).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>");
  const out = [];
  let list = null, quote = [];
  const flushQuote = () => { if (quote.length) { out.push(`<blockquote>${quote.map(inline).join("<br>")}</blockquote>`); quote = []; } };
  const flushList = () => { if (list) { out.push(`<ul>${list.map((l) => `<li>${inline(l)}</li>`).join("")}</ul>`); list = null; } };
  for (const line of text.split(/\r?\n/)) {
    const h = /^(#{1,4})\s+(.*)$/.exec(line);
    if (h) { flushList(); flushQuote(); const n = Math.min(4, h[1].length + 1); out.push(`<h${n}>${inline(h[2])}</h${n}>`); continue; }
    if (/^>\s?/.test(line)) { flushList(); quote.push(line.replace(/^>\s?/, "")); continue; }
    flushQuote();
    const li = /^\s*[-*]\s+(.*)$/.exec(line);
    if (li) { (list ??= []).push(li[1]); continue; }
    if (list && /^\s{2,}\S/.test(line)) { list[list.length - 1] += " " + line.trim(); continue; }
    flushList();
    if (line.trim()) out.push(`<p>${inline(line)}</p>`);
  }
  flushList(); flushQuote();
  return out.join("\n");
}

export function renderReport(main, report, job) {
  const unverified = (report.citation_checks || []).filter((c) => !c.quote_verified).length;
  const allowed = !!report.export_allowed;
  main.innerHTML = `
    <div class="wrap report">
      <section class="card export-card ${allowed ? "ok" : "blocked"}" aria-labelledby="exp-h">
        <div>
          <h1 id="exp-h" class="h-md">${allowed ? `${icon("check")} Export allowed` : `${icon("warn")} Export blocked`}</h1>
          <p class="export-msg">${esc(report.export_message)}</p>
          <p class="subtle">${plural((report.citation_checks || []).length, "quote")} checked, ${unverified} unverified · ${plural((report.wording_violations || []).length, "wording issue")} · run <span class="mono">${esc(report.run_id)}</span></p>
          ${report.wording_violations?.length ? `<ul class="reasons">${report.wording_violations.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>` : ""}
        </div>
        ${allowed ? `<div class="export-btns">
          <a class="primary" href="${api.exportUrl(job.job_id, "md")}" download>${icon("download")} Markdown</a>
          <a class="secondary" href="${api.exportUrl(job.job_id, "pdf")}" download>${icon("download")} PDF</a></div>` : ""}
      </section>
      <article class="card md" aria-label="Report preview">${md(report.markdown || "")}</article>
    </div>`;
}
