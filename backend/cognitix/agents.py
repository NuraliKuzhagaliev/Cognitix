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
    type: Literal["zone_entry", "dwell", "line_cross", "count", "missing", "proximity", "none"] = Field(
        description="zone_entry: an object moves into the zone. dwell: an object stays in the zone at least "
                    "min_seconds. line_cross: an object crosses a line (passages, gates, counting people). count: at "
                    "least min_count objects are in the zone at once. missing: an object lacks another one it must "
                    "have on it (a person without a helmet or vest; other_class = the missing item). proximity: an "
                    "object comes close to an object of other_class (a person near a forklift)")
    subject: str = Field(description="class id that triggers the event")
    other_class: Optional[str] = Field(description="missing: the class that must be on the subject (e.g. helmet); "
                                                   "proximity: the other class (e.g. forklift); else null. Must be "
                                                   "one of objects")
    min_seconds: Optional[float] = Field(description="dwell: seconds in the zone before the event; else null")
    min_count: Optional[int] = Field(description="count: how many objects at once make the event; else null")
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
    task: Literal["detection", "classification", "segmentation"] = Field(
        description="detection: find and box objects. classification: decide which ONE state the whole frame (or the "
                    "drawn zone) is in, e.g. zone occupied / free, spill / no spill, door open / closed. "
                    "segmentation: outline amorphous regions pixel by pixel and measure how much of the frame (or "
                    "zone) they cover, e.g. a spill or puddle on the floor, smoke, rust")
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
- task=classification when the request asks for the state of the scene or of an area rather than for objects:
  then objects are 2-6 mutually exclusive states (e.g. occupied, free) with clear descriptions, event=null, and if
  the state is about an area ask to draw it (answer_by_action=draw_zone): the classifier then looks only at that
  area. detector_prompts for states: a few words describing the state.
- task=segmentation when the request is about the extent, size, area or outline of shapeless stuff (liquid spills,
  puddles, smoke, rust, dirt) rather than counting things or a yes/no state: objects are the 1-3 kinds of stuff to
  outline, event=null; ask to draw a zone only if the request names an area to measure in.
- interpretation: explain plainly how the trigger verb is understood (e.g. "drives into" = the object's floor point moves
  from outside to inside the zone; staying inside is not a new event).
- detector_prompts: words a generic detector knows; add a broader everyday word when the class is specialised.
- event.type: pick the kind of rule the request describes (see the field). For missing and proximity both classes
  must be in objects (e.g. person and helmet). line_cross needs no zone question: the user draws the line later.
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


class FrameClass(BaseModel):
    label: str = Field(description="exactly one class id from the list")
    confidence: float = Field(description="0..1")
    uncertain: bool = Field(description="true if the image is ambiguous between classes or hard to see")
    note: str = Field(description="Short note in the user's language on why, empty if obvious")


CLASSIFIER_SYSTEM = """You label images for an image-classification dataset. Choose exactly ONE class from the list
for the whole image, by the class descriptions. Confidence must reflect real doubt; mark uncertain when the image
is between two classes, blurred, dark or mostly hidden."""

CLASSIFIER_ESTIMATE_USD = 0.008  # per image: a crop at most 768 px, one short answer


def _class_lines(classes: list[dict]) -> str:
    return "\n".join(f"- {c['name']}: {c.get('description', '')}" for c in classes)


def classifier_cache_key(image_sha: str, spec_version: int, classes: list[dict]) -> str:
    return llm.cache_key("classifier", image_sha, config.MODEL, config.PROMPT_VERSION, str(spec_version),
                         _class_lines(classes))


ZONE_NOTE = ("Flat grey pixels are outside the zone and must be ignored. Judge only the non-grey area: an object "
             "counts as soon as any part of it is visible there, even if most of it is in the grey part.")


def classify_frame(project_id: str, jpeg: bytes, image_sha: str, classes: list[dict], spec_version: int,
                   request_text: str = "", zoned: bool = False) -> llm.CallResult:
    """One class for the image (a frame or its zone crop; `zoned`: the outside of the zone is greyed out)."""
    return llm.call_structured(
        role="labeler",
        project_id=project_id,
        system=CLASSIFIER_SYSTEM,
        content=[
            llm.image_block(jpeg),
            {"type": "text", "text": (ZONE_NOTE + "\n" if zoned else "") + f"Classes:\n{_class_lines(classes)}\n"
             f"Write `note` in the language of this user request: {request_text[:300]!r}"},
        ],
        schema=FrameClass,
        effort="low",
        max_tokens=2000,
        estimate_usd=CLASSIFIER_ESTIMATE_USD,
        key=classifier_cache_key(image_sha, spec_version, classes),
    )


# ---------- engineer ----------


def plan_training(project_id: str, system: str, text: str, schema: type[BaseModel],
                  estimate_usd: float = 0.03) -> llm.CallResult:
    """Training plan for the confirmed dataset. The schema (train_plan._schema) only allows what the task can train."""
    return llm.call_structured(
        role="engineer",
        project_id=project_id,
        system=system,
        content=[{"type": "text", "text": text}],
        schema=schema,
        effort="medium",
        max_tokens=6000,
        estimate_usd=estimate_usd,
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
