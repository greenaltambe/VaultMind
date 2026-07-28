import { ItemView, MarkdownRenderer, WorkspaceLeaf } from 'obsidian';
import { renderSourceLink } from './SourceLink';
import { SourceCitation } from './apiClient';

export class VaultChatView extends ItemView {
	messageCallback: (message: string) => Promise<{ answer: string; sources: SourceCitation[] }>;
	messageContainer: HTMLDivElement;
	inputEl: HTMLInputElement;

	constructor(
		leaf: WorkspaceLeaf,
		messageCallback: (message: string) => Promise<{ answer: string; sources: SourceCitation[] }>
	) {
		super(leaf);
		this.messageCallback = messageCallback;
	}

	getViewType(): string {
		return "vault-chat-view";
	}

	getDisplayText(): string {
		return "Vault Chat";
	}

	async onOpen() {
		const container = this.containerEl.children[1];
		container.empty();
		container.addClass("vault-chat-container");

		// Header
		container.createEl("h4", { text: "Vault Chat" });

		// Message list container
		this.messageContainer = container.createDiv({ cls: "vault-chat-messages" });

		// Input container
		const inputContainer = container.createDiv({ cls: "vault-chat-input-container" });

		this.inputEl = inputContainer.createEl("input", {
			type: "text",
			placeholder: "Type a message...",
			cls: "vault-chat-input"
		});

		const sendButton = inputContainer.createEl("button", {
			text: "Send",
			cls: "vault-chat-send-btn"
		});

		const handleSend = async () => {
			const text = this.inputEl.value.trim();
			if (!text) return;
			this.inputEl.value = "";

			// 1. Add user message
			await this.addMessage("user", text);

			// 2. Add loading state indicator
			const loadingEl = await this.addMessage("assistant", "Thinking...");

			try {
				// 3. Invoke callback to get RAG answer
				const response = await this.messageCallback(text);
				loadingEl.remove();
				
				// 4. Add assistant message with sources
				await this.addMessage("assistant", response.answer, response.sources);
			} catch (e) {
				loadingEl.remove();
				await this.addMessage("assistant", `Error: ${e instanceof Error ? e.message : "failed to generate response."}`);
			}
		};

		sendButton.addEventListener("click", handleSend);
		this.inputEl.addEventListener("keydown", (e) => {
			if (e.key === "Enter") {
				handleSend();
			}
		});
	}

	async onClose() {
		// Cleanup if needed
	}

	async addMessage(role: "user" | "assistant", text: string, sources?: SourceCitation[]): Promise<HTMLDivElement> {
		const messageEl = this.messageContainer.createDiv({
			cls: `vault-chat-message vault-chat-message-${role}`
		});

		const textEl = messageEl.createDiv({ cls: "vault-chat-message-text" });
		if (role === "assistant") {
			// Obsidian's renderer provides its native Markdown, GFM table, and
			// fenced-code syntax highlighting support.
			await MarkdownRenderer.renderMarkdown(text, textEl, "", this);
		} else {
			textEl.setText(text);
		}

		if (sources && sources.length > 0) {
			const sourcesContainer = messageEl.createDiv({ cls: "vault-chat-sources" });
			sourcesContainer.createEl("span", { text: "Sources: ", cls: "vault-chat-sources-label" });

			sources.forEach((source) => {
				renderSourceLink(sourcesContainer, source, this.app);
			});
		}

		// Auto-scroll message container to bottom
		this.messageContainer.scrollTop = this.messageContainer.scrollHeight;

		return messageEl;
	}
}
