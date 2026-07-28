import { App, TFile } from 'obsidian';
import { SourceCitation } from './apiClient';

/**
 * Renders a clickable source link for an Obsidian note in the chat view.
 * Clicking the link opens the note in the main workspace pane.
 */
export function renderSourceLink(container: HTMLElement, source: SourceCitation, app: App): HTMLElement {
	const noteTarget = source.note_path.replace(/\.md$/i, '');
	const linkEl = container.createEl("span", {
		text: `[[${source.note_title}]]`,
		attr: {
			title: source.heading
				? `${source.note_path} — ${source.heading}`
				: source.note_path
		},
		cls: "vault-chat-source-link"
	});

	linkEl.addEventListener("click", async (e) => {
		e.preventDefault();
		// Resolve by vault-relative path first. Titles are not necessarily unique
		// across folders, while note_path always identifies the indexed note.
		const file = app.vault.getAbstractFileByPath(source.note_path);
		if (file instanceof TFile) {
			await app.workspace.getLeaf(false).openFile(file);
			return;
		}
		app.workspace.openLinkText(noteTarget, "", false);
	});

	return linkEl;
}
