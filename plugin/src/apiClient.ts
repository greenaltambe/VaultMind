import { requestUrl } from 'obsidian';

export interface SourceCitation {
	note_title: string;
	note_path: string;
	heading?: string | null;
}

export async function queryBackend(
	baseUrl: string,
	question: string,
	provider: string,
	apiKey: string,
	model: string | null,
	localUrl: string | null = null,
	maxOutputTokens: string | null = null
): Promise<{ answer: string; sources: SourceCitation[] }> {
	const url = `${baseUrl.replace(/\/$/, "")}/query`;

	const requestBody: any = {
		question: question,
		provider: provider,
		api_key: apiKey || null,
		model: model || null,
		max_output_tokens: maxOutputTokens ? Number(maxOutputTokens) : null
	};

	if (provider === 'local') {
		requestBody.base_url = localUrl || null;
	}

	const response = await requestUrl({
		url: url,
		method: 'POST',
		headers: {
			'Content-Type': 'application/json'
		},
		body: JSON.stringify(requestBody),
		throw: false
	});

	if (response.status !== 200) {
		let errorMessage = "Failed to query server.";
		try {
			const errJson = response.json;
			if (errJson && errJson.detail) {
				errorMessage = errJson.detail;
			}
		} catch (e) {}
		throw new Error(errorMessage);
	}

	return response.json;
}

export async function ingestVault(
	baseUrl: string,
	vaultPath: string
): Promise<{ chunks_indexed: number }> {
	const url = `${baseUrl.replace(/\/$/, "")}/ingest`;

	const response = await requestUrl({
		url: url,
		method: 'POST',
		headers: {
			'Content-Type': 'application/json'
		},
		body: JSON.stringify({
			vault_path: vaultPath
		}),
		throw: false
	});

	if (response.status !== 200) {
		let errorMessage = "Failed to ingest vault.";
		try {
			const errJson = response.json;
			if (errJson && errJson.detail) {
				errorMessage = errJson.detail;
			}
		} catch (e) {}
		throw new Error(errorMessage);
	}

	return response.json;
}
