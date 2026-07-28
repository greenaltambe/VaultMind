import { Plugin, WorkspaceLeaf, Notice } from 'obsidian';
import { VaultChatView } from './src/ChatView';
import { VaultChatSettingTab } from './src/SettingsTab';
import { queryBackend, ingestVault, SourceCitation } from './src/apiClient';

export interface VaultMindSettings {
	backendUrl: string;
	provider: string;
	apiKey: string;
	model: string;
	localUrl: string;
	maxOutputTokens: string;
}

export const DEFAULT_SETTINGS: VaultMindSettings = {
	backendUrl: 'http://localhost:8001',
	provider: 'claude',
	apiKey: '',
	model: '',
	localUrl: 'http://localhost:11434/v1',
	maxOutputTokens: ''
};

export default class VaultMindPlugin extends Plugin {
	settings: VaultMindSettings;

	async onload() {
		console.log('Loading VaultMind plugin');
		await this.loadSettings();

		// Register the custom chat view
		this.registerView(
			"vault-chat-view",
			(leaf: WorkspaceLeaf) => new VaultChatView(leaf, this.handleQuery.bind(this))
		);

		// Register the settings tab
		this.addSettingTab(new VaultChatSettingTab(this.app, this));

		// Register a ribbon icon to activate the chat view
		this.addRibbonIcon('dice', 'VaultMind Chat', () => {
			this.activateView();
		});

		// Register command to open chat view
		this.addCommand({
			id: 'open-vault-chat',
			name: 'Open Vault Chat',
			callback: () => {
				this.activateView();
			}
		});

		// Register command to trigger vault re-indexing
		this.addCommand({
			id: 'reindex-vault',
			name: 'Re-index vault',
			callback: () => {
				this.handleReindex();
			}
		});
	}

	onunload() {
		console.log('Unloading VaultMind plugin');
	}

	async loadSettings() {
		this.settings = Object.assign({}, DEFAULT_SETTINGS, await this.loadData());
	}

	async saveSettings() {
		await this.saveData(this.settings);
	}

	async activateView() {
		const { workspace } = this.app;

		let leaf = workspace.getLeavesOfType("vault-chat-view")[0];
		if (!leaf) {
			const rightLeaf = workspace.getRightLeaf(false);
			if (rightLeaf) {
				leaf = rightLeaf;
				await leaf.setViewState({
					type: "vault-chat-view",
					active: true,
				});
			}
		}

		if (leaf) {
			workspace.revealLeaf(leaf);
		}
	}

	async handleQuery(message: string): Promise<{ answer: string; sources: SourceCitation[] }> {
		// Call server query API using configured plugin settings
		return await queryBackend(
			this.settings.backendUrl,
			message,
			this.settings.provider,
			this.settings.apiKey,
			this.settings.model,
			this.settings.localUrl,
			this.settings.maxOutputTokens
		);
	}

	async handleReindex() {
		const vaultPath = (this.app.vault.adapter as any).basePath;
		if (!vaultPath) {
			new Notice("Error: Could not determine vault base path.");
			return;
		}

		new Notice("Indexing vault notes... Please wait.");
		try {
			const res = await ingestVault(this.settings.backendUrl, vaultPath);
			new Notice(`Successfully indexed ${res.chunks_indexed} note chunks!`);
		} catch (e) {
			new Notice(`Failed to index vault: ${e instanceof Error ? e.message : String(e)}`);
		}
	}
}
