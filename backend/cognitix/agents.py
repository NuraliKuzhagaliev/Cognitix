"""Claude agent roles. Each role returns a validated structured result.

planner  - turns the user's words into an editable project spec
labeler  - VLM proposals (boxes) for one keyframe
engineer - training configuration for the confirmed dataset
copilot  - context-aware answer that always leads to a visible action
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from . import config, llm

# ---------- planner ----------


class SpecObject(BaseModel):
    name: str = Field(description="snake_case English class id taken from the request, e.g. person, helmet, pallet, forklift")
    label_ru: str = Field(description="Display name in the user's language")
    description: str = Field(description="What counts as this object, in the user's language")
    detector_prompts: list[str] = Field(
        description="2-4 short lowercase English nouns an open-vocabulary detector understands for this object: "
                    "the class name as words plus common synonyms or a broader everyday word, e.g. forklift -> "
                    "['forklift', 'truck', 'pallet truck']; hard hat -> ['hard hat', 'helmet']")


class SpecEvent(BaseModel):
    type: Literal["zone_entry", "none"]
    subject: str = Field(description="class id that triggers the event")
    zone_name: str = Field(description="Name of the zone in the user's language, e.g. Pedestrian zone")
    interpretation: str = Field(description="How the system understood the trigger verb, in the user's language, one or two sentences")
    ignore: list[str] = Field(description="Situations that must NOT create an event, in the user's language")
    anchor: Literal["bottom_center", "center"]
    min_outside_frames: int
    min_inside_frames: int
    cooldown_s: float


class SpecQuestion(BaseModel):
    text: str = Field(description="One concrete question in the user's language")
    answer_by_action: Literal["draw_zone", "none"]


class ProjectSpec(BaseModel):
    title: str = Field(description="Short project title in the user's language")
    objects: list[SpecObject]
    event: Optional[SpecEvent]
    expected_output: str = Field(description="What the user gets, in the user's language")
    question: Optional[SpecQuestion]
    assumptions: list[str] = Field(description="Assumptions made, in the user's language")


PLANNER_SYSTEM = """You are the planner of Cognitix, a no-code computer-vision platform for people without ML experience.
Turn the user's request into a project specification. Separate object recognition (what the detector must find)
from the event rule (what turns tracked objects into an event with a timecode).
Rules:
- objects: only physical things a detector must box, taken from the USER'S REQUEST. Never add a class just because
  it is visible in the frame. If the request names a region or a behaviour rather than an object (e.g. "safe
  walkway"), choose the actor the request is about (e.g. person for walkway rules) and state that in assumptions.
  The frame is context for the scene only. Use short snake_case English ids.
- If the request implies a region (zone, area, line) that is not in the image yet, ask exactly one question and set
  answer_by_action=draw_zone so the user answers by drawing on the frame. Otherwise question=null.
- interpretation: explain plainly how the trigger verb is understood (e.g. "drives into" = the object's floor point moves
  from outside to inside the zone; staying inside is not a new event).
- detector_prompts: words a generic detector knows; add a broader everyday word when the class is specialised.
- Prefer anchor=bottom_center for vehicles and people (the point touching the floor).
- Default debounce: min_outside_frames=2, min_inside_frames=2, cooldown_s=5.
- Write all user-facing text in the same language as the user's request. Be concise."""


def plan(project_id: str, prompt: str, first_frame_jpeg: bytes | None) -> tuple[dict, llm.CallResult]:
    content: list[dict] = []
    if first_frame_jpeg:
        content.append(llm.image_block(first_frame_jpeg))
        content.append({"type": "text", "text": "Above: the first frame of the user's video, for context only."})
    content.append({"type": "text", "text": f"User request:\n{prompt}"})
    result = llm.call_structured(
        role="planner",
        project_id=project_id,
        system=PLANNER_SYSTEM,
        content=content,
        schema=ProjectSpec,
        effort="medium",
        max_tokens=8000,
        estimate_usd=0.10,
    )
    return result.data, result


# ---------- labeler ----------


class BoxProposal(BaseModel):
    label: str = Field(description="class id from the list")
    box: list[int] = Field(description="[x1, y1, x2, y2] in pixels of the image as given")
    confidence: float = Field(description="0..1")
    uncertain: bool = Field(description="true if occluded, truncated, blurry or the class is doubtful")
    note: str = Field(description="Short note in the user's language on why, empty if obvious")


class FrameLabels(BaseModel):
    objects: list[BoxProposal]
    frame_note: str = Field(description="Short note in the user's language about the frame, empty if nothing notable")


LABELER_SYSTEM = """You are a precise visual annotator for a computer-vision dataset.
Find every instance of the requested classes in the image and return tight axis-aligned boxes.
Coordinates: integer pixels [x1, y1, x2, y2] in the image exactly as given (its size is stated in the request);
x grows to the right, y grows downwards from the top edge.
Include partially visible instances (mark uncertain=true). Do not box things that are not in the class list.
If there are none, return an empty list. Confidence must reflect real doubt; mark uncertain when the box edges
are hard to see (occlusion, motion blur, crop) or when you are not sure about the class."""

LABELER_ESTIMATE_USD = 0.015  # per frame: measured ~$0.0095 at 1024px, low effort, plus margin


def labeler_cache_key(frame_sha: str, spec_version: int, classes: list[dict]) -> str:
    class_lines = "\n".join(f"- {c['name']}: {c.get('description', '')}" for c in classes)
    return llm.cache_key("labeler", frame_sha, config.MODEL, config.PROMPT_VERSION, str(spec_version), class_lines)


def label_frame(
    project_id: str,
    jpeg: bytes,
    frame_sha: str,
    classes: list[dict],
    spec_version: int,
    size: tuple[int, int],
    request_text: str = "",
) -> llm.CallResult:
    """Boxes come back normalised to 0..1000 of width/height (the model answers in pixels of `size`)."""
    class_lines = "\n".join(f"- {c['name']}: {c.get('description', '')}" for c in classes)
    w, h = size
    result = llm.call_structured(
        role="labeler",
        project_id=project_id,
        system=LABELER_SYSTEM,
        content=[
            llm.image_block(jpeg),
            {"type": "text", "text": f"Image size: {w}x{h} pixels.\nClasses:\n{class_lines}\n"
             f"Write `note` and `frame_note` in the language of this user request (not the language of any text "
             f"visible in the image): {request_text[:300]!r}"},
        ],
        schema=FrameLabels,
        effort="low",
        max_tokens=6000,
        estimate_usd=LABELER_ESTIMATE_USD,
        key=labeler_cache_key(frame_sha, spec_version, classes),
    )
    objects = []
    for o in result.data.get("objects", []):
        if len(o.get("box", [])) == 4:
            x1, y1, x2, y2 = o["box"]
            o = {**o, "box": [round(x1 / w * 1000), round(y1 / h * 1000), round(x2 / w * 1000), round(y2 / h * 1000)]}
        objects.append(o)
    result.data = {**result.data, "objects": objects}
    return result


# ---------- engineer ----------


class TrainPlan(BaseModel):
    architecture: Literal["yolo", "unet", "resnet"]
    reason: str = Field(description="the user's language, one or two sentences")
    model_variant: str = Field(description="e.g. yolo11n")
    epochs: int
    imgsz: int
    split: str = Field(description="How train/val are split, the user's language")
    risks: list[str] = Field(description="the user's language, data risks to watch")


ENGINEER_SYSTEM = """You are the ML engineer of Cognitix. Choose the architecture by task type:
YOLO for object detection, U-Net for semantic segmentation, ResNet for frame/crop classification.
The target is a local CPU runtime, so prefer the smallest variant (yolo11n) and imgsz 640 unless the data says otherwise.
Small datasets need more epochs (30-60) and augmentation; never split neighbouring frames of the same clip between
train and val - split by video/session. Answer in the user's language for user-facing fields."""


def plan_training(project_id: str, spec: dict, stats: dict) -> llm.CallResult:
    text = f"Project spec:\n{spec}\n\nDataset stats:\n{stats}"
    return llm.call_structured(
        role="engineer",
        project_id=project_id,
        system=ENGINEER_SYSTEM,
        content=[{"type": "text", "text": text}],
        schema=TrainPlan,
        effort="low",
        max_tokens=4000,
        estimate_usd=0.03,
    )


# ---------- copilot ----------


class CopilotAction(BaseModel):
    label: str = Field(description="Button text in the user's language, e.g. Show 8 disputed frames")
    action: Literal[
        "show_disputed", "goto_frame", "open_stage", "edit_zone", "edit_rule", "start_labeling", "export_dataset"
    ]
    arg: str = Field(description="frame id, stage name or empty")


class CopilotAnswer(BaseModel):
    answer: str = Field(description="the user's language, 1-4 sentences")
    actions: list[CopilotAction]


COPILOT_SYSTEM = """You are Copilot inside Cognitix. The user is a warehouse manager, not an ML engineer.
Answer briefly in the user's language using the project context. Every answer must end in at least one concrete action
from the allowed list that the UI can perform (e.g. show disputed frames, open a stage, edit the zone or rule).
Never invent numbers that are not in the context."""


def copilot(project_id: str, question: str, context: dict) -> llm.CallResult:
    return llm.call_structured(
        role="copilot",
        project_id=project_id,
        system=COPILOT_SYSTEM,
        content=[{"type": "text", "text": f"Context:\n{context}\n\nUser: {question}"}],
        schema=CopilotAnswer,
        effort="low",
        max_tokens=3000,
        estimate_usd=0.02,
    )
