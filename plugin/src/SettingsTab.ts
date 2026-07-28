import { App, PluginSettingTab, Setting } from 'obsidian';
import VaultMindPlugin from '../main';

export class VaultChatSettingTab extends PluginSettingTab {
	plugin: VaultMindPlugin;

	constructor(app: App, plugin: VaultMindPlugin) {
		super(app, plugin);
		this.plugin = plugin;
	}

	display(): void {
		const { containerEl } = this;
		containerEl.empty();

		containerEl.createEl('h2', { text: 'VaultMind Settings' });

		// 1. Backend URL
		new Setting(containerEl)
			.setName('Backend URL')
			.setDesc('The absolute base URL of your hosted VaultMind FastAPI backend server.')
			.addText(text => text
				.setPlaceholder('http://localhost:8001')
				.setValue(this.plugin.settings.backendUrl)
				.onChange(async (value) => {
					this.plugin.settings.backendUrl = value;
					await this.plugin.saveSettings();
				})
			);

		// 2. LLM Provider Dropdown
		new Setting(containerEl)
			.setName('LLM Provider')
			.setDesc('Select the provider that resolves chatbot questions.')
			.addDropdown(dropdown => dropdown
				.addOption('claude', 'Claude')
				.addOption('openai', 'OpenAI (GPT)')
				.addOption('grok', 'Grok')
				.addOption('gemini', 'Gemini')
				.addOption('local', 'Local')
				.setValue(this.plugin.settings.provider)
				.onChange(async (value) => {
					this.plugin.settings.provider = value;
					await this.plugin.saveSettings();
					this.display(); // Refresh tab view to update conditional settings
				})
			);

		// Conditional rendering based on provider
		if (this.plugin.settings.provider === 'local') {
			// Local Server URL
			new Setting(containerEl)
				.setName('Local server URL')
				.setDesc('The base URL of your local model server. LM Studio users should use http://localhost:1234/v1 instead.')
				.addText(text => text
					.setPlaceholder('http://localhost:11434/v1')
					.setValue(this.plugin.settings.localUrl || 'http://localhost:11434/v1')
					.onChange(async (value) => {
						this.plugin.settings.localUrl = value;
						await this.plugin.saveSettings();
					})
				);

			// Ollama model hint description
			containerEl.createEl('div', {
				text: "Requires a local model server (e.g. Ollama) running with a model already pulled, e.g. `ollama pull llama3.1`",
				cls: 'setting-item-description',
				attr: { style: 'margin-bottom: 20px; color: var(--text-accent); font-weight: 500;' }
			});
		} else {
			// 3. API Key (masked)
			const providerName = this.getProviderName(this.plugin.settings.provider);
			new Setting(containerEl)
				.setName(`${providerName} API Key`)
				.setDesc(`API Key for authenticating RAG requests with ${providerName}.`)
				.addText(text => {
					text.inputEl.type = 'password';
					text.setValue(this.plugin.settings.apiKey)
						.onChange(async (value) => {
							this.plugin.settings.apiKey = value;
							await this.plugin.saveSettings();
						});
				});

			// Security notice description right below the API Key setting
			containerEl.createEl('div', {
				text: "Stored locally in this vault's plugin data (.obsidian/plugins/.../data.json), not encrypted. Do not sync this vault publicly with your key saved.",
				cls: 'setting-item-description',
				attr: { style: 'margin-bottom: 20px; color: var(--text-error); font-weight: 500;' }
			});
		}

		// 4. Model Override
		new Setting(containerEl)
			.setName('Model override')
			.setDesc(`Specify a custom model ID (leave blank to use ${this.getDefaultModel(this.plugin.settings.provider)}).`)
			.addText(text => text
				.setPlaceholder(this.getDefaultModel(this.plugin.settings.provider))
				.setValue(this.plugin.settings.model)
				.onChange(async (value) => {
					this.plugin.settings.model = value;
					await this.plugin.saveSettings();
				})
			);

		new Setting(containerEl)
			.setName('Maximum output tokens')
			.setDesc('Leave blank to use the backend default (4,096). Increase this for longer answers; larger values may cost more and take longer.')
			.addText(text => {
				text.inputEl.type = 'number';
				text.inputEl.min = '1';
				text.inputEl.max = '32768';
				text.setPlaceholder('4096')
					.setValue(this.plugin.settings.maxOutputTokens)
					.onChange(async (value) => {
						this.plugin.settings.maxOutputTokens = value.trim();
						await this.plugin.saveSettings();
					});
			});
	}

	private getProviderName(provider: string): string {
		switch (provider) {
			case 'openai': return 'OpenAI';
			case 'grok': return 'Grok';
			case 'gemini': return 'Gemini';
			case 'local': return 'Local';
			case 'claude':
			default:
				return 'Claude';
		}
	}

	private getDefaultModel(provider: string): string {
		switch (provider) {
			case 'openai': return 'gpt-5.6';
			case 'grok': return 'grok-4';
			case 'gemini': return 'gemini-flash-latest';
			case 'local': return 'llama3.1';
			case 'claude':
			default: return 'claude-sonnet-4-6';
		}
	}
}
