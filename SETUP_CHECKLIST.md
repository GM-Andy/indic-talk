# Starting a new project with a new orchestrator

About 15 minutes. Nothing on the HPC needs to change: the pollers talk only to GitHub.

1. Create the project. Paste the text between the rules in PROJECT_INSTRUCTIONS.md into its instructions.
2. Add the repositories: GM-Andy/indic-talk, tanmayBeginsJourney/ArticSync, tanmayBeginsJourney/hpc-queue,
   tanmayBeginsJourney/autoresearch-lab. GitHub must be connected (https://claude.ai/connect-github) and the
   Claude GitHub app installed on each repo.
3. Environment: reuse the existing cloud environment if you can (it already holds the secrets and network rules).
   If you make a new one, add the env vars listed in CONDITIONS.md (COLAB_ADC_JSON, YTDLP_COOKIES_B64,
   KAGGLE_API_TOKEN, HF_TOKEN) from your own sources, and allow github.com, huggingface.co, kaggle.com,
   YouTube and Google/Colab hosts.
4. Project files: copy the old project's files folder (Library) into the new one, at least `handoff/`,
   `articsync-standards/`, `ideas/`, `paper-blueprint/`, `mentor-email/`, `ratemix/`, `encoder-design/`.
   A copy of the shared folder can also be made from a thread: ask it to zip /mnt/project-files/.
5. Memory: ask the new orchestrator to import `memory/` from the handoff branch into project memory
   (one file per subject, keep MEMORY.md as the index).
6. Hand over in-flight work: let running threads in the old project finish their current step. Only one project
   should publish tasks to the HPC backlog at a time, so stop the old threads before the new project queues work.
7. First message: "Read the handoff branch of GM-Andy/indic-talk and tell me the state in five lines and what runs next."
8. Move the daily handoff refresh: delete the old project's scheduled task "Refresh handoff branch" and ask the
   new orchestrator to create one with the prompt in README.md.
