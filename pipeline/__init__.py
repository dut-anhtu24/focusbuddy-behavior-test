"""
FocusBuddy Integrated Pipeline: Module 1 -> Module 2 -> Module 3.
Exports:
- FocusBuddyPipeline: Master orchestrator class.
- PipelineResult: Data contract for end-to-end frame processing.
"""

from .focus_buddy_pipeline import FocusBuddyPipeline, PipelineResult

__all__ = ["FocusBuddyPipeline", "PipelineResult"]
