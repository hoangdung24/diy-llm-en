// One-off: add alt text to raw <img> tags in chapter markdown.
// Alt text comes from the figure caption in the <p> that follows the image.
// Run: node scripts/add-img-alt.mjs
import { readFileSync, writeFileSync } from 'node:fs';
import { globSync } from 'node:fs';
import { join } from 'node:path';

const files = globSync('src/content/docs/*.md');

const stripTags = (s) => s.replace(/<[^>]+>/g, '').replace(/\s+/g, ' ').trim();

// Drop a leading "Figure 12.3" / "Fig 9.1" style label and trailing period.
const cleanCaption = (s) =>
	s.replace(/^(?:Figure|Fig\.?)\s*[\d.]+[:\s]*/i, '').replace(/\.$/, '').trim();

let touched = 0;

for (const file of files) {
	const lines = readFileSync(file, 'utf8').split('\n');
	for (let i = 0; i < lines.length; i++) {
		const line = lines[i];
		// Skip inline code spans: only handle real tags.
		lines[i] = line.replace(/<img\b[^>]*>/g, (tag, offset) => {
			if (tag.includes(' alt=')) return tag;
			if (line[offset - 1] === '`') return tag; // literal `<img>` in prose
			// Find the caption in the next few lines.
			let caption = '';
			for (let j = i + 1; j < Math.min(i + 6, lines.length); j++) {
				const t = lines[j].trim();
				if (t.startsWith('<p>')) {
					caption = cleanCaption(stripTags(t));
					break;
				}
				if (t.startsWith('<img') || t.startsWith('</div') || t === '') continue;
				break;
			}
			if (!caption) return tag;
			touched++;
			return tag.replace(/\/?>$/, (end) => ` alt="${caption.replace(/"/g, '&quot;')}"${end === '/>' ? ' />' : '>'}`);
		});
	}
	writeFileSync(file, lines.join('\n'));
}

console.log(`added alt to ${touched} img tags`);
