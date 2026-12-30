// Build both Philosophical Magazine proofs and their editable ZIP from the working manuscript.
// Run with node paper/scripts/package_submission.mjs OUTPUT_DIRECTORY (requires latexmk and zip).
import { execFileSync } from 'node:child_process';
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

if (!process.argv[2]) throw Error('Supply a directory for the three submission files.');
const destination = resolve(process.argv[2]);
const paper = fileURLToPath(new URL('../', import.meta.url));
const build = mkdtempSync(join(tmpdir(), 'philmag-'));
const read = name => readFileSync(join(paper, name), 'utf8');
const write = (name, contents) => writeFileSync(join(build, name), contents);
const run = (program, args) => execFileSync(program, args, { cwd: build, encoding: 'utf8' });
console.log('Build directory:', build);

const raw = String.raw;
const floats = /\\begin\{(figure|table)\}(?:\[[^\]]+\])?([\s\S]*?)\\end\{\1\}/g;
const source = read('main.tex').replace(/^[ \t]*%.*\n/gm, '');
const start = source.indexOf(raw`\section{Introduction}`);
const end = source.indexOf(raw`\section*{`, start);
const si = source.indexOf(raw`\section*{Supplementary information}`);
const appendix = source.indexOf(raw`\appendix`, si);
if (!(0 < start && start < end && end < si && si < appendix)) {
    throw Error('Check the main text, supplementary material and appendix boundaries.');
}

// Count main-text prose. Exclude headings, citations, mathematics, captions and editorial notes.
const prose = source.slice(start, end)
    .replace(floats, ' ')
    .replace(/\\begin\{equation\}[\s\S]*?\\end\{equation\}|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)/g, ' ')
    .replace(/\\(?:subsection|section|label|cite|eqref|ref|planned|begin|end)\{[^}]*\}/g, ' ')
    .replace(/\\(?:Gls|gls)\{(\w+)\}/g, '$1')
    .replace(/\\(?:carh|FoFo|qFoFo|Riso)\b/g, ' term ')
    .replace(/\\[a-zA-Z]+/g, ' ');
const words = prose.match(/[\p{L}\d]+(?:['’.,-][\p{L}\d]+)*/gu).length;

// Keep the source convenient for editing in place. Only the journal copy has end matter floats.
const tables = [], figures = [], captions = [];
function collect(text, prefix = '') {
    let figureNumber = 0, tableNumber = 0;
    return text.replace(floats, (_, type, body) => {
        const label = body.match(/\\label\{([^}]+)\}/)?.[1];
        if (!label) throw Error('Missing ' + type + ' label.');
        if (type === 'table') {
            const number = prefix + ++tableNumber;
            tables.push(raw`\clearpage
\renewcommand{\thetable}{${number}}
\begin{table}[p]${body}\end{table}`);
        } else {
            const number = prefix + ++figureNumber;
            const split = body.match(/^([\s\S]*?)\\caption\{([\s\S]*)\}\s*\\label\{[^}]+\}\s*$/);
            if (!split) throw Error('Check the caption of ' + label);
            figures.push(raw`\clearpage
\renewcommand{\thefigure}{${number}}
\begin{figure}[p]
    \refstepcounter{figure}\label{${label}}${split[1].trimEnd()}
    \par\medskip\textbf{Figure \thefigure}
\end{figure}`);
            captions.push(raw`\noindent\textbf{Figure ${number}.} ${split[2].replace(/^%/, '').trim()}\par`);
        }
        return raw`\par\smallskip\noindent[Insert ${type === 'table' ? 'Table' : 'Figure'}~\ref{${label}} near here.]\par`;
    });
}

const main = collect(source.slice(0, si)).replace(raw`\begin{document}`,
    raw`\newcommand{\ManuscriptWords}{${words}}
\begin{document}`);
const supplementary = source.slice(si, appendix).trimEnd();
let appendixIndex = 0;
const appendices = source.slice(appendix, source.lastIndexOf(raw`\end{document}`))
    .replace(/\\input\{(appendix-[\w-]+)\}/g, (_, name) =>
        collect(read(name + '.tex').replace(/^%.*\n/gm, ''), String.fromCharCode(65 + appendixIndex++)));
const submission = [main, appendices, ...tables, ...figures, raw`\clearpage
\section*{Figure captions}`, ...captions, raw`\clearpage`, supplementary, raw`\end{document}`, ''].join('\n\n');

write('main.tex', submission);
write('anonymous.tex', '\\def\\AnonymousReview{}\n\\input{main.tex}\n');
const assets = ['refs.bib', 'interact.cls', 'tfq.bst'];
for (const match of submission.matchAll(/\\includegraphics(?:\[[^\]]*\])?\{(figures\/[\w.-]+)\}/g)) {
    assets.push(match[1].endsWith('.pdf') ? match[1] : match[1] + '.pdf');
}
mkdirSync(join(build, 'figures'));
for (const name of new Set(assets)) copyFileSync(join(paper, name), join(build, name));

const outputs = new Map([['main', 'Manuscript-with-author-details.pdf'], ['anonymous', 'Manuscript-anonymous.pdf']]);
for (const name of outputs.keys()) {
    run('latexmk', ['-pdf', '-interaction=nonstopmode', '-halt-on-error', name + '.tex']);
    const log = readFileSync(join(build, name + '.log'), 'utf8');
    if (/undefined (references|citations)|multiply defined|Overfull|^!/im.test(log)) {
        throw Error('Check the LaTeX warnings in ' + join(build, name + '.log'));
    }
}
const archive = 'LaTeX-Source-Files.zip';
run('zip', ['-Xq', archive, 'main.tex', 'anonymous.tex', 'main.bbl', ...new Set(assets)]);
run('unzip', ['-tq', archive]);
mkdirSync(destination, { recursive: true });
for (const [name, filename] of outputs) copyFileSync(join(build, name + '.pdf'), join(destination, filename));
copyFileSync(join(build, archive), join(destination, archive));
console.log(words, 'main-text words.', (source.match(/\\planned\{/g) ?? []).length,
    'editorial placeholders in main.tex. Check these and the appendices before submission.');
