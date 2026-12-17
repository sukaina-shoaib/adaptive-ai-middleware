
/*
 * Askly API Client
 *
 * Handles communication between the frontend
 * and the API Gateway.
 */

// API configuration
// Demo mode is disabled for the actual backend.
const config = {
    demo: false,
    gateway: ''
};

class AsklyAPI {

    // Send an HTTP POST request to the API Gateway.
    async request(path, body) {

        const options = {
            method: 'POST',
            body
        };

        // Convert ordinary request data into JSON.
        // FormData is preserved for file uploads.
        if (!(body instanceof FormData)) {
            options.headers = {
                'Content-Type': 'application/json'
            };

            options.body = JSON.stringify(body);
        }

        // Send the request and receive the response.
        const response = await fetch(
            config.gateway + path,
            options
        );

        const data = await response.json();

        // Handle unsuccessful requests.
        if (!response.ok) {
            throw new Error(
                typeof data.detail === 'string'
                    ? data.detail
                    : 'Request failed (' + response.status + ')'
            );
        }

        return data;
    }


    // Start a new request with a prompt and attachments.
    async start(prompt, files, spell, sessionId, chatId) {

        // Return a preview response when demo mode is enabled.
        if (config.demo) {
            return {
                request_id: crypto.randomUUID(),
                session_id: sessionId || crypto.randomUUID(),
                predicted_output_types: [],
                status: 'awaiting_selection'
            };
        }

        // Prepare the prompt and spelling correction setting.
        const body = new FormData();

        body.append('prompt', prompt);

        body.append(
            'spelling_correction',
            String(spell)
        );

        // Include the existing session ID when available.
        if (sessionId) {
            body.append('session_id', sessionId);
        }

        // Include the current conversation ID when available.
        if (chatId) {
            body.append('chat_id', chatId);
        }

        // Add all uploaded files to the request.
        files.forEach(file => {
            body.append('files', file);
        });

        // Submit the request to the API Gateway.
        return this.request('/api/requests', body);
    }


    // Confirm output types, response styles and prompt choice.
    async confirm(id, types, styles, promptChoice) {

        // Return a preview response in demo mode.
        if (config.demo) {
            return {
                status: 'preview',
                message: 'Selections saved in this preview. Connect the gateway to run real Qwen optimization and SDTC.'
            };
        }

        // Send the confirmed selections to the gateway.
        return this.request(
            '/api/requests/' + encodeURIComponent(id) + '/confirm',
            {
                selected_output_types: types,
                styles,
                prompt_choice: promptChoice
            }
        );
    }


    // Submit additional information for clarification.
    async clarify(id, prompt, files) {

        // Prepare the clarification prompt.
        const body = new FormData();

        body.append('prompt', prompt);

        // Include any additional attachments.
        files.forEach(file => {
            body.append('files', file);
        });

        // Send the clarification to the existing request.
        return this.request(
            '/api/requests/' + encodeURIComponent(id) + '/clarify',
            body
        );
    }
}
