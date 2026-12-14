Cortex
Self-improving personal AI assistant for Windows — conversation, automation, computer vision, and autonomous self-programming.

![Cortex architecture diagram](docs/cortex-diagram.png)

Overview
Cortex is an advanced AI platform that combines autonomous decision-making with versatile automation capabilities. It pairs a local neural-network intent classifier with a large language model (LLM) served through Ollama, enabling both computational intelligence and natural language understanding. The system retains conversational context, learns from interactions, performs complex multi-step tasks, and expands its own capabilities autonomously.

Key Features
1. Self-Programming Module (SPM)
When Cortex receives a request or task that has no existing function, its recognition system (intent matching plus an AST-generated function index) identifies the missing functionality.
The request is sent to the LLM, which interprets the requirement and generates a structured Python module — function name, trigger phrases, and source code.
The generated code is validated (syntax-checked), written to Function/Generated/, registered in the function index, and executed like any built-in module. Its trigger phrases persist in DataBase/generated_functions.json, so future similar requests run instantly without another LLM call.
This lets Cortex learn new capabilities over time, dynamically extending its functionality without manual intervention.

2. Automation Across Platforms
Controls desktop applications, media, and the web.
Performs routine operations: file/image management, automated email, alarms and timers, web browsing, image generation and search, and system media/brightness control.

3. Communication & Integration
Conversational chatbot powered by an LLM with retained context — local Ollama by default, or any OpenAI-compatible API (OpenAI, OpenRouter, Groq, LM Studio, ...) configurable from the GUI's Settings tab.
Voice input (speech recognition) and output (text-to-speech) through the Arms/ modules.

4. Adaptive Intelligence
Learns and adapts to user preferences, workflows, and operational patterns.
Stores conversation history and generated-function knowledge to improve efficiency over time.

5. Computer Vision
Virtual mouse control via hand tracking (MediaPipe).
Object tracking and multi-object tracking (YOLOv10 + DeepSORT).
Eye-controlled mouse and pose estimation (MoveNet) utilities.

6. Extensible & Modular Design
Clean module layout: Nervous_sys/ (brain + self-programming), Arms/ (voice), Function/ (automation), Computer_Vision/ (tracking).
New capabilities can be added as plain Python modules under Function/ — SPM discovers and indexes them automatically.

Getting Started
python gui.py         # graphical interface (chat + profile tabs)
python main.py        # launcher — type "wake up" to boot Cortex
python cortex.py      # run the assistant directly
python Nervous_sys/Train.py   # retrain the intent classifier

Requirements: Python 3.10+, Ollama (with the phi3 model), and the packages listed in DataBase/requirements.txt.

Applications
Personal Productivity: Automate repetitive tasks, manage communications, and organize workflows.
Smart Home & IoT: Control devices, monitor systems, and integrate multiple platforms.
Web & Data Analytics: Perform web scraping, data aggregation, and report generation.
AI Research & Development: A testbed for LLM integration, autonomous code generation, and adaptive AI workflows.

Impact
Cortex demonstrates next-level AI autonomy, bridging conversational intelligence, task automation, and self-programming. By autonomously generating new code functions, indexing them, and integrating them into its workflow, Cortex is a dynamic, self-extending AI system — a concept at the frontier of AI-driven productivity and intelligent systems.

License
MIT License

Copyright (c) [2025] [Jeeshan Havi]

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (Cortex), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, subject to the following conditions:

Credit Requirement: The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
Users must give credit to the original creator ([Jeeshan Havi]) in any use, distribution, or derivative works.

The Software is provided "as is", without warranty of any kind, express or implied, including but not limited to the warranties of merchantability, fitness for a particular purpose, and noninfringement. In no event shall the authors or copyright holders be liable for any claim, damages, or other liability, whether in an action of contract, tort, or otherwise, arising from, out of, or in connection with the Software or the use or other dealings in the Software.

Contact
*Jeeshan Havi / jeeshanhavi@proton.me
