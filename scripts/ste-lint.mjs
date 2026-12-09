/**
 * Simple-English (ASD-STE100, Plain mode) lint for chapter prose.
 *
 * Reports per file: em-dashes, contractions, semicolons, banned modals,
 * bare check/verify/config words, and sentences over the length limit.
 *
 * Code blocks, inline code, math, link targets, and URLs are excluded from
 * the prose checks, because the style rules do not apply to them.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const docsDir = path.join(root, 'src/content/docs');

const LIMITS = { default: 25, procedural: 20 };

const BANNED_MODALS = /\b(should|would|may|might|could)\b/gi;
const CONTRACTION = /\b(?:it's|don't|doesn't|isn't|aren't|can't|couldn't|won't|wouldn't|shouldn't|hasn't|haven't|we're|they're|you're|that's|there's|let's|we've|i've|i'm)\b/gi;
const BARE_WORDS = /\b(check|verify|validate|ensure|config(?!uration)|setup|utilize|leverage|in order to|simply|seamlessly|robust|comprehensive|crucial|basically|actually|delve|unlock|harness|realm|landscape|testament|it is worth noting|in conclusion|not just)\b/gi;

/** Strip code, math, headings-nonsense, and HTML so only prose is linted. */
function stripNonProse(text) {
	const lines = [];
	let inFence = false;
	for (const raw of text.split('\n')) {
		const line = raw;
		if (/^\s*(```|~~~)/.test(line)) {
			inFence = !inFence;
			lines.push('');
			continue;
		}
		if (inFence) {
			lines.push('');
			continue;
		}
		lines.push(line);
	}
	let out = lines.join('\n');
	out = out.replace(/`[^`]*`/g, ' ');
	out = out.replace(/\$\$[\s\S]*?\$\$/g, ' ');
	out = out.replace(/\$[^$\n]*\$/g, ' ');
	out = out.replace(/<[^>]+>/g, ' ');
	// HTML entities are payload, not prose.
	out = out.replace(/&(?:emsp|ensp|nbsp|amp|lt|gt|quot|apos|#\d+|#x[0-9a-f]+);/gi, ' ');
	// Markdown link and image targets, and bare URLs, are payload.
	out = out.replace(/\]\(([^)]+)\)/g, '] ');
	out = out.replace(/https?:\/\/\S+/g, ' ');
	// Product and tool names that contain a flagged word.
	out = out.replace(/lm-evaluation-harness/g, 'LLMEVAL');
	return out;
}

/** Remove frontmatter for the word checks. */
function stripFrontmatter(text) {
	if (text.startsWith('---')) {
		const end = text.indexOf('\n---', 3);
		if (end !== -1) text = text.slice(text.indexOf('\n', end + 1) + 1);
	}
	return text;
}

function countMatches(text, re) {
	re.lastIndex = 0;
	const matches = text.match(re);
	return matches ? matches.length : 0;
}

function splitSentences(prose) {
	return prose
		.split(/(?<=[.!?])["'”’]?\s+|\n+/)
		.flatMap((s) => s.split(/(?<=[.!?])["'”’]?\s*\*+\s*/))
		.map((s) => s.replace(/\s+/g, ' ').replace(/^\s*(?:[-*+]|\d+\.|>+)\s*/, '').trim())
		.filter(Boolean);
}

function isProcedural(block) {
	// Procedural only when most sentences are numbered or bulleted steps.
	const lines = block.split('\n').filter((l) => l.trim());
	const stepLines = lines.filter((l) => /^\s*(?:\d+\.|[-*+]\s)/.test(l));
	return lines.length > 0 && stepLines.length / lines.length > 0.5;
}

function analyseFile(file) {
	const raw = fs.readFileSync(file, 'utf8');
	const withoutFm = stripFrontmatter(raw);
	const prose = stripNonProse(withoutFm);

	const emDash = (prose.match(/—/g) || []).length +
		(prose.match(/(?<!-|-)--(?!-)/g) || []).length;
	const semicolons = (prose.match(/;/g) || []).length;
	const contractions = countMatches(prose, CONTRACTION);
	const modals = countMatches(prose, BANNED_MODALS);
	const bare = countMatches(prose, BARE_WORDS);
	const cjk = (prose.match(/[\u4e00-\u9fff]/g) || []).length;

	const sentences = splitSentences(prose);
	const procedural = isProcedural(prose);
	const limit = procedural ? LIMITS.procedural : LIMITS.default;
	const longSentences = sentences.filter((s) => s.split(/\s+/).length > limit);

	const issues = [];
	if (emDash) issues.push(`${emDash} em-dash(es)`);
	if (semicolons) issues.push(`${semicolons} semicolon(s)`);
	if (contractions) issues.push(`${contractions} contraction(s)`);
	if (modals) issues.push(`${modals} banned modal(s) should/would/may/might/could`);
	if (bare) issues.push(`${bare} word(s) to swap (check/verify/config/simply/...)`);
	if (cjk) issues.push(`${cjk} CJK char(s)`);
	if (longSentences.length) issues.push(`${longSentences.length} sentence(s) over ${limit} words`);

	return {
		rel: path.relative(root, file),
		words: prose.split(/\s+/).filter(Boolean).length,
		issues,
		longSentences,
	};
}

const files = fs
	.readdirSync(docsDir)
	.filter((f) => f.endsWith('.md') || f.endsWith('.mdx'))
	.map((f) => path.join(docsDir, f))
	.sort();

if (files.length === 0) {
	console.log('No content files found in src/content/docs.');
	process.exit(0);
}

let totalIssues = 0;
let totalWords = 0;
for (const file of files) {
	const { rel, words, issues, longSentences } = analyseFile(file);
	totalWords += words;
	if (issues.length === 0) {
		console.log(`ok    ${rel} (${words} words)`);
		continue;
	}
	totalIssues += issues.length;
	console.log(`warn  ${rel} (${words} words)`);
	for (const issue of issues) console.log(`        - ${issue}`);
	for (const s of longSentences.slice(0, 3)) {
		console.log(`        > ${s.slice(0, 100)}${s.length > 100 ? '...' : ''}`);
	}
}

console.log('');
console.log(`${files.length} files, ${totalWords} words, ${totalIssues} issue group(s).`);
