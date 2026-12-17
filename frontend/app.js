
/*
 * Askly Frontend Application
 *
 * Handles user input, attachments, output selection,
 * speech recognition, API communication and chat history.
 */

// Get an HTML element using its ID.
const $ = id => document.getElementById(id);

// Initialize the API client.
const api = new AsklyAPI();


// Available output types.
const outputTypes = {
    text: 'Written explanation',
    code: 'Programming code',
    diagram: 'Flowcharts and UML',
    image: 'Generated visuals',
    chart: 'Data visualization'
};


// Available response styles.
const styles = {
    default: 'Natural response',
    academic: 'Formal and academic',
    quick: 'Brief and direct',
    examples: 'Example based',
    structured: 'Organized sections',
    beginner: 'Easy to understand',
    detailed: 'In-depth explanation',
    step_by_step: 'Sequential explanation'
};


// Main frontend application class.
class ChatApp {

    // ==========================================
    // 1. Application Initialization
    // ==========================================

    constructor() {

        this.files = [];
        this.session = null;
        this.request = null;
        this.stage = 'idle';
        this.busy = false;
        this.chatId = null;
        this.messages = [];
        this.title = 'New chat';

        this.bind();
        this.welcome();
        this.refreshHistory();
    }


    // ==========================================
    // 2. Event Handling
    // ==========================================

    bind() {

        // Send button and form submission.
        $('composer').onsubmit = e => {
            e.preventDefault();
            this.send();
        };

        // File upload button.
        $('upload').onchange = e => {
            this.addFiles([...e.target.files]);
            e.target.value = '';
        };

        // Start a new conversation.
        $('new').onclick = () => this.reset();

        // Open and close the sidebar.
        $('menu').onclick = () =>
            document.body.classList.toggle('sidebar-open');

        $('overlay').onclick = () =>
            document.body.classList.remove('sidebar-open');

        // Change the application theme.
        $('theme').onclick = () => {

            document.body.classList.toggle('dark');

            localStorage.setItem(
                'askly-theme',
                document.body.classList.contains('dark')
                    ? 'dark'
                    : 'light'
            );
        };

        // Restore the previously selected theme.
        document.body.classList.toggle(
            'dark',
            localStorage.getItem('askly-theme') === 'dark'
        );

        // Microphone button.
        $('mic').onclick = () => this.speak();

        // Suggested prompts.
        document.querySelectorAll('.suggestions button')
            .forEach(b => b.onclick = () => {
                $('prompt').value = b.textContent;
                $('prompt').focus();
            });

        // Send the prompt when Enter is pressed.
        // Shift + Enter allows a new line.
        $('prompt').onkeydown = e => {

            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                this.send();
            }
        };
    }


    // Display a notification to the user.
    notice(text) {
        $('notice').textContent = text;
    }


    // ==========================================
    // 3. Attachment Management
    // ==========================================

    addFiles(files) {

        // Combine existing and newly selected files.
        const next = [...this.files, ...files];

        // Check attachment count and total file size.
        if (
            next.length > 5 ||
            next.reduce((n, f) => n + f.size, 0) >
                200 * 1024 * 1024
        ) {
            this.notice(
                'Maximum 5 files and 200 MiB combined.'
            );

            return;
        }

        // Reject empty files and unsupported formats.
        if (
            files.some(f =>
                f.size === 0 ||
                f.type.startsWith('video/') ||
                /\.(exe|zip|rar|mp4|mov|avi|mkv|webm)$/i.test(f.name)
            )
        ) {
            this.notice(
                'Empty files, video, executables and archives are not supported.'
            );

            return;
        }

        // Store accepted attachments.
        this.files = next;

        // Update attachment previews.
        this.renderFiles();
    }


    // Display the selected attachments.
    renderFiles() {

        $('files').replaceChildren();

        this.files.forEach((f, i) => {

            // Create an attachment preview.
            const chip = document.createElement('span');

            chip.className = 'chip';

            chip.textContent =
                f.name + ' · ' +
                (f.size / 1024).toFixed(1) + ' KB';

            // Create the remove attachment button.
            const b = document.createElement('button');

            b.type = 'button';
            b.textContent = '×';

            b.setAttribute(
                'aria-label',
                'Remove ' + f.name
            );

            // Remove the selected attachment.
            b.onclick = () => {
                this.files.splice(i, 1);
                this.renderFiles();
            };

            chip.append(b);
            $('files').append(chip);
        });
    }


    // ==========================================
    // 4. Message Display
    // ==========================================

    message(text, user = false, record = true) {

        // Store the message in conversation history.
        if (record)
            this.messages.push({ text, user });

        // Remove the welcome screen.
        $('welcome')?.remove();

        // Create a message element.
        const div = document.createElement('div');

        div.className =
            'message' + (user ? ' user' : '');

        div.textContent = text;

        // Display the message.
        $('chat').append(div);

        // Scroll to the latest message.
        $('chat').scrollTop = $('chat').scrollHeight;

        return div;
    }


    // Enable or disable controls during processing.
    lock(value) {

        this.busy = value;

        $('status').textContent = value
            ? 'Processing request…'
            : $('status').textContent;

        $('send').disabled = value;
        $('new').disabled = value;
    }


    // ==========================================
    // 5. Send Prompt and Attachments
    // ==========================================

    async send() {

        // Prevent overlapping requests.
        if (this.busy)
            return;

        // Require output confirmation when necessary.
        if (this.stage === 'selection') {

            this.notice(
                'Confirm the output types and styles first.'
            );

            return;
        }

        // Read the user prompt.
        const prompt = $('prompt').value;

        // Check whether the request contains input.
        if (!prompt.trim() && !this.files.length) {

            this.notice(
                'Enter a prompt or attach a file.'
            );

            return;
        }

        // Lock the interface during processing.
        this.lock(true);

        const files = [...this.files];

        try {

            // Create or reuse a conversation ID.
            const chatId =
                this.chatId || crypto.randomUUID();

            // Send a new request or clarification.
            const data = this.stage === 'clarify'
                ? await api.clarify(
                    this.request,
                    prompt,
                    files
                )
                : await api.start(
                    prompt,
                    files,
                    true,
                    this.session,
                    chatId
                );

            // Initialize a new conversation.
            if (!this.chatId) {

                this.chatId = chatId;

                this.title =
                    (prompt || 'New chat').slice(0, 100);
            }

            // Display the user prompt and attachment names.
            this.message(
                prompt + (
                    files.length
                        ? '\nAttachments: ' +
                          files.map(f => f.name).join(', ')
                        : ''
                ),
                true
            );

            // Clear the input area.
            $('prompt').value = '';

            this.files = [];

            this.renderFiles();

            // Store session and request identifiers.
            this.session =
                data.session_id || this.session;

            this.request =
                data.request_id || this.request;

            // Process the gateway response.
            this.handle(data);

            this.notice('Request received.');

            // Save conversation history.
            await this.save();

        } catch (e) {

            // Display processing errors.
            this.notice(
                e.message.includes('predict')
                    ? 'Intent Detection is unavailable. Please retry when it is running.'
                    : e.message
            );

        } finally {

            // Unlock the interface.
            this.lock(false);
        }
    }


    // ==========================================
    // 6. Handle Gateway Responses
    // ==========================================

    handle(data) {

        this.lastData = data;

        // Display the current processing status.
        $('status').textContent = ({
            awaiting_selection: 'Choose your response',
            clarify: 'More information needed',
            ready_for_compression: 'Prompt optimized',
            failed: 'Request failed'
        })[data.status] || 'Ready';

        // Display intent prediction and output selection.
        if (data.status === 'awaiting_selection') {

            this.stage = 'selection';

            this.select(
                data.predicted_output_types || [],
                data
            );

        // Request additional information.
        } else if (data.status === 'clarify') {

            this.stage = 'clarify';

            this.message(
                data.question ||
                data.message ||
                'Please provide more information.'
            );

        // Display the processing result.
        } else {

            this.stage = 'idle';

            this.message(
                data.message ||
                data.final_response ||
                (
                    data.status === 'failed'
                        ? (
                            data.question ||
                            'Optimization failed. Start a new request.'
                        )
                        : 'Stage completed.'
                )
            );

            // Display the optimized prompt when available.
            if (data.optimized_prompt)
                this.message(data.optimized_prompt);
        }
    }


    // ==========================================
    // 7. Output Type and Style Selection
    // ==========================================

    select(predicted, data) {

        // Create the selection panel.
        const panel = this.message(
            config.demo
                ? 'Preview: choose output types manually. No intent model is connected.'
                : 'Confirm the suggested output types.'
        );

        // Build a group of selection checkboxes.
        const build = (title, items, selected) => {

            const h = document.createElement('strong');

            h.textContent = title;
            panel.append(h);

            const grid = document.createElement('div');

            grid.className = 'choices';

            Object.entries(items)
                .forEach(([key, desc]) => {

                    const label =
                        document.createElement('label');

                    label.className = 'choice';

                    const input =
                        document.createElement('input');

                    input.type = 'checkbox';
                    input.value = key;
                    input.checked = selected.includes(key);

                    const text =
                        document.createElement('span');

                    text.textContent = ({
                        beginner: 'Beginner',
                        step_by_step: 'Step-by-step'
                    })[key] || (
                        key[0].toUpperCase() +
                        key.slice(1)
                    );

                    const small =
                        document.createElement('small');

                    small.textContent = desc;

                    text.append(small);
                    label.append(input, text);
                    grid.append(label);
                });

            panel.append(grid);

            return grid;
        };


        // Allow the user to review spelling corrections.
        // Exact expressions are preserved for runtime patches.

        let promptChoice='corrected';

        if (data.original_text !== data.corrected_text) {

            const review =
                document.createElement('label');

            review.textContent =
                'Automatically corrected: '+data.corrected_text+' (uncheck to use original) ';

            const check =
                document.createElement('input');

            check.type = 'checkbox';

            check.checked=true;check.onchange=()=>promptChoice=check.checked?'corrected':'original';

            review.append(check);
            panel.append(review);
        }


        // Display predicted output types.
        const outputs = build(
            'Output types',
            outputTypes,
            predicted.map(x => String(x).toLowerCase())
        );

        // Display available response styles.
        const preferences = build(
            'Response styles',
            styles,
            []
        );

        // Create the Continue button.
        const button =
            document.createElement('button');

        button.className = 'primary';
        button.textContent = 'Continue';

        panel.append(button);


        // Execute when Continue is clicked.
        button.onclick = async () => {

            if (this.busy)
                return;

            // Retrieve the selected checkbox values.
            const values = grid =>
                [...grid.querySelectorAll('input:checked')]
                    .map(x => x.value);

            const types = values(outputs),
                  selected = values(preferences);

            // Require at least one output type and style.
            if (!types.length || !selected.length) {

                this.notice(
                    'Choose at least one output type and one style.'
                );

                return;
            }

            this.lock(true);

            button.disabled = true;

            try {

                // Send confirmed selections to the gateway.
                const data = await api.confirm(
                    this.request,
                    types,
                    selected,
                    promptChoice
                );

                // Disable the completed selection controls.
                panel.querySelectorAll('input')
                    .forEach(x => x.disabled = true);

                // Display the next processing result.
                this.handle(data);

                await this.save();

            } catch (e) {

                button.disabled = false;

                this.notice(
                    e.message.includes('predict')
                        ? 'Intent Detection is unavailable. Please retry when it is running.'
                        : e.message
                );

            } finally {

                this.lock(false);
            }
        };

        $('chat').scrollTop = $('chat').scrollHeight;
    }


    // ==========================================
    // 8. Speech Recognition
    // ==========================================

    speak() {

        // Use the browser's speech recognition API.
        const Speech =
            window.SpeechRecognition ||
            window.webkitSpeechRecognition;

        // Check browser compatibility.
        if (!Speech) {

            this.notice(
                'Speech recognition is unavailable in this browser. Try Chrome or Edge.'
            );

            return;
        }

        const recognition = new Speech();

        recognition.lang = 'en-US';

        // Insert recognized speech into the prompt field.
        recognition.onresult = e => {

            $('prompt').value +=
                ($('prompt').value ? ' ' : '') +
                e.results[0][0].transcript;

            this.notice(
                'Review your transcript before sending.'
            );
        };

        // Handle microphone errors.
        recognition.onerror = e =>
            this.notice('Microphone: ' + e.error);

        // Enable the microphone after recognition ends.
        recognition.onend = () =>
            $('mic').disabled = false;

        try {

            recognition.start();

            $('mic').disabled = true;

            this.notice('Listening...');

        } catch (e) {

            this.notice(
                e.message.includes('predict')
                    ? 'Intent Detection is unavailable. Please retry when it is running.'
                    : e.message
            );
        }
    }


    // ==========================================
    // 9. Welcome Screen
    // ==========================================

    welcome() {

        // Display the original welcome screen.
        $('chat').innerHTML =
            '<div id="welcome">' +
            '<div class="welcome-mark">A</div>' +
            '<h2>What can I help you with?</h2>' +
            '<p>Think smarter. Create better with Askly.</p>' +
            '<div class="suggestions">' +
            '<button>Analyze a document</button>' +
            '<button>Generate Python code</button>' +
            '<button>Create an architecture diagram</button>' +
            '<button>Visualize data</button>' +
            '</div></div>';

        // Connect the suggested prompt buttons.
        document.querySelectorAll('.suggestions button')
            .forEach(b => b.onclick = () => {

                $('prompt').value = b.textContent;

                $('prompt').focus();
            });
    }


    // ==========================================
    // 10. Chat History API
    // ==========================================

    async historyRequest(path, method = 'GET', body) {

        // Communicate with the chat history endpoints.
        const r = await fetch(
            '/api/chats' + path,
            {
                method,

                headers: body
                    ? { 'Content-Type': 'application/json' }
                    : {},

                body: body
                    ? JSON.stringify(body)
                    : undefined
            }
        );

        if (!r.ok)
            throw Error(
                'Chat history could not be accessed.'
            );

        return r.json();
    }


    // Retrieve saved conversations.
    async refreshHistory() {

        try {

            this.history =
                await this.historyRequest('');

            this.renderHistory();

        } catch (e) {

            this.notice(e.message);
        }
    }


    // ==========================================
    // 11. Display Conversation History
    // ==========================================

    renderHistory() {

        $('history').replaceChildren();

        for (const chat of (this.history || [])) {

            // Create a conversation row.
            const row =
                document.createElement('div');

            row.className =
                'history-row' +
                (chat.id === this.chatId ? ' active' : '');

            // Create the open conversation button.
            const button =
                document.createElement('button');

            button.className = 'chat-open';
            button.textContent = chat.title;

            button.onclick = () =>
                this.openChat(chat.id);

            row.append(button);


            // Create Rename and Delete actions.
            for (const [label, action] of [

                // Rename a saved conversation.
                [
                    'Rename',

                    async () => {

                        const title = window.prompt(
                            'Chat name',
                            chat.title
                        );

                        if (!title)
                            return;

                        const data =
                            await this.historyRequest(
                                '/' + chat.id
                            );

                        await this.historyRequest(
                            '/' + chat.id,
                            'PUT',
                            {
                                title: title.slice(0, 120),
                                messages: data.messages
                            }
                        );

                        if (this.chatId === chat.id)
                            this.title = title.slice(0, 120);

                        await this.refreshHistory();
                    }
                ],

                // Delete a saved conversation.
                [
                    'Delete',

                    async () => {

                        if (!window.confirm(
                            'Delete this conversation?'
                        ))
                            return;

                        await this.historyRequest(
                            '/' + chat.id,
                            'DELETE'
                        );

                        if (this.chatId === chat.id)
                            this.reset();

                        await this.refreshHistory();
                    }
                ]

            ]) {

                const b =
                    document.createElement('button');

                b.className = 'action';

                b.textContent =
                    label === 'Rename' ? '✎' : '×';

                b.title = label;

                b.setAttribute(
                    'aria-label',
                    label + ' ' + chat.title
                );

                b.onclick = async () => {

                    if (this.busy)
                        return;

                    try {

                        await action();

                    } catch (e) {

                        this.notice(e.message);
                    }
                };

                row.append(b);
            }

            $('history').append(row);
        }
    }


    // ==========================================
    // 12. Save Conversation
    // ==========================================

    async save() {

        // Create a conversation ID when necessary.
        if (!this.chatId) {

            this.chatId = crypto.randomUUID();

            this.title = (
                this.messages.find(m => m.user)?.text ||
                'New chat'
            ).slice(0, 100);
        }

        try {

            // Save the title and messages.
            await this.historyRequest(
                '/' + this.chatId,
                'PUT',
                {
                    title: this.title,
                    messages: this.messages
                }
            );

            await this.refreshHistory();

        } catch (e) {

            this.notice(
                'History not saved: ' + e.message
            );
        }
    }


    // ==========================================
    // 13. Open Saved Conversation
    // ==========================================

    async openChat(id) {

        if (this.busy)
            return;

        try {

            // Retrieve the selected conversation.
            const chat =
                await this.historyRequest('/' + id);

            this.reset();

            this.chatId = id;
            this.title = chat.title;
            this.messages = chat.messages;

            $('chat').replaceChildren();

            // Restore all saved messages.
            for (const m of this.messages)
                this.message(m.text, m.user, false);

            this.renderHistory();

            this.notice(
                'Saved conversation opened. New prompts start a new pipeline request.'
            );

        } catch (e) {

            this.notice(e.message);
        }
    }


    // ==========================================
    // 14. Start a New Conversation
    // ==========================================

    reset() {

        if (this.busy)
            return;

        // Reset the application state.
        this.chatId = null;
        this.title = 'New chat';
        this.messages = [];
        this.session = null;
        this.request = null;
        this.stage = 'idle';
        this.files = [];

        // Reset the interface.
        this.renderFiles();
        this.welcome();

        $('prompt').value = '';

        $('status').textContent = 'Ready';

        this.notice(
            'Up to 5 attachments · 200 MiB combined'
        );

        document.body.classList.remove('sidebar-open');

        this.renderHistory();
    }
}


// ==========================================
// 15. Start the Application
// ==========================================

new ChatApp();
