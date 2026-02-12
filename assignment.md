Design a solution (pipeline + architecture) that analyzes CCTV video streams in real time
and detects potential security threats in the context of predictive security.
•
• Examples of threats (non-exhaustive):
• left/abandoned object
• weapon / dangerous object
• conflict between people / aggression / physical fight
• theft / suspicious behavior leading to theft
• intrusion, suspicious movement patterns, loitering
Test videos will be provided as an attachment.
•
• Goal
• We expect a state-of-the-art (SOTA) approach that:
• runs in real time
• generates alerts + a short situation description
• is designed for local processing (on-prem / edge) with no cloud dependency for inference
• Deliverables
• Design document including:
• the proposed pipeline (processing steps and the outputs between steps)
• the proposed architecture
• the selected methods and models
• a proposal for data storage (DB/storage): what to store (incidents, metadata, events, clips),
how to query/search, and retention
• Architecture diagram (image or Mermaid) showing components and data flows.
• Mini-PoC on one of the provided test videos:
• detection of at least 1–2 threat types
• a dockerized solution including a complete docker-compose
• a short README describing how to run it (preferably locally)