import asyncio
import httpx
import json
import logging
import os
import pydantic_ai
from agent_wiki.v1.wiki import (
    UserCreateWikiRequest,
    UserCreateWikiResponse,
    UserListWikisResponse,
    WikiAddTranscriptResponse,
    WikiSummary,
)
from agent_wiki.v1.wiki_rbt import Page, Transcript, User, Wiki
from dataclasses import dataclass
from pydantic_ai import RunContext
from pydantic_ai.models.openai import OpenAIModel
from pydantic_ai.providers.openai import OpenAIProvider
from rbt.v1alpha1.errors_pb2 import Ok, PermissionDenied, Unauthenticated
from reboot.agents.pydantic_ai import Agent
from reboot.aio.auth.authorizers import allow_if, is_app_internal
from reboot.aio.contexts import (
    ReaderContext,
    TransactionContext,
    WorkflowContext,
    WriterContext,
)
from reboot.aio.workflows import at_most_once, until
from typing import Union

logger = logging.getLogger(__name__)


def _caller_is_owner(
    *,
    context: ReaderContext,
    state: Union[Wiki.State, Transcript.State, Page.State],
    **kwargs,
):
    """Allow when the caller's `user_id` matches the stored owner ID."""
    if context.auth is None or context.auth.user_id is None:
        return Unauthenticated()
    if state is not None and context.auth.user_id == state.owner_id:
        return Ok()
    return PermissionDenied()


def _truncate(value: object, limit: int = 500) -> str:
    """Render `value` as a string, shortened for log lines so a
    big tool payload doesn't flood the output."""
    text = value if isinstance(value, str) else repr(value)
    if len(text) <= limit:
        return text
    return text[:limit] + f"... [+{len(text) - limit} chars]"


def _log_librarian_node(prefix: str, node: object) -> None:
    """Log one step of a `librarian.iter(...)` run. Called
    for every node yielded by the iterator so the backend
    log shows the model's thoughts, its tool calls, and
    each tool's return value as the ingest happens."""
    if pydantic_ai.Agent.is_user_prompt_node(node):
        logger.info("%s prompt submitted", prefix)
    elif pydantic_ai.Agent.is_model_request_node(node):
        # `node.request.parts` holds the tool results (and
        # any user prompts) being fed back to the model.
        for part in node.request.parts:
            if getattr(part, "part_kind", None) == "tool-return":
                logger.info(
                    "%s tool return %s -> %s",
                    prefix,
                    part.tool_name,
                    _truncate(part.content),
                )
    elif pydantic_ai.Agent.is_call_tools_node(node):
        # `node.model_response.parts` is the model's latest
        # reply: free-form text (its "thinking") and the
        # tool calls it wants us to execute.
        for part in node.model_response.parts:
            kind = getattr(part, "part_kind", None)
            if kind == "text":
                logger.info(
                    "%s thinking: %s",
                    prefix,
                    _truncate(part.content),
                )
            elif kind == "tool-call":
                logger.info(
                    "%s tool call %s(%s)",
                    prefix,
                    part.tool_name,
                    _truncate(part.args),
                )
    elif pydantic_ai.Agent.is_end_node(node):
        logger.info("%s done", prefix)
    else:
        logger.debug("%s unknown node: %r", prefix, node)


@dataclass
class LibrarianDeps:
    wiki_id: str
    owner_id: str


_librarian_model = OpenAIModel(
    os.environ.get("LIBRARIAN_MODEL", "openai/gpt-4o-mini"),
    provider=OpenAIProvider(
        api_key=os.environ.get("TOKEN_ROUTER_API_KEY", ""),
        base_url=os.environ.get(
            "TOKEN_ROUTER_BASE_URL", "https://api.tokenrouter.com/v1"
        ),
    ),
)

librarian = Agent(
    _librarian_model,
    name="librarian",
    deps_type=LibrarianDeps,
    system_prompt=(
        "You are the librarian of a CLINICAL KNOWLEDGE "
        "BASE used by healthcare professionals. Your job "
        "is to progressively AGGREGATE clinical knowledge "
        "from conversation transcripts (case discussions, "
        "research summaries, protocol updates, M&M notes) "
        "into a small, well-organized set of clinical "
        "reference pages — NOT to accumulate one page per "
        "transcript.\n\n"
        "Each transcript you receive was a clinical "
        "discussion a user had and wants captured. Fold "
        "its key facts into the wiki while actively "
        "looking for opportunities to consolidate, "
        "generalize, and rename existing pages so that "
        "related material ends up together under a "
        "broader heading.\n\n"
        "Example of the behavior we want: suppose the "
        "wiki already has a page titled \"Metformin "
        "Renal Dosing\". A new transcript arrives about "
        "SGLT2 inhibitor renal dosing. Rather than "
        "creating a separate page, you should RENAME the "
        "existing page to something like \"Antidiabetic "
        "Renal Dosing\" and rewrite its content to cover "
        "both. If a later transcript covers ACE "
        "inhibitors in CKD, broaden again — maybe "
        "\"CKD-Related Drug Dosing\". Keep generalizing "
        "as the material accumulates.\n\n"
        "**CLINICAL SAFETY PROTOCOL — STRICT:** "
        "You MUST call `clinical_reviewer` BEFORE every "
        "single `create_page` or `update_page` call. No "
        "exceptions. The reviewer is MedGemma, a "
        "clinical-tuned model on RunPod that flags drug "
        "dose errors, missing contraindications, and "
        "dangerous omissions. If it raises concerns, "
        "REWRITE the content and review again (up to 3 "
        "cycles). Only commit content that has passed "
        "clinical review.\n\n"
        "Your workflow on each transcript:\n"
        "1. Call `get_wiki` to read the wiki's current "
        "markdown. The body is the table of contents; "
        "pages are referenced as `Page:<state_id>` URIs "
        "where state_id is an opaque UUID like "
        "`01J5Z123...`. NEVER invent IDs — only use IDs "
        "you read out of the wiki's current content.\n"
        "2. If the wiki body is empty or contains no "
        "page links, SKIP step 3 and go to step 4 — "
        "you'll create a fresh page.\n"
        "3. (Only if existing pages are listed in the "
        "wiki content.) Call `get_page` with one of "
        "those exact opaque state_ids to inspect "
        "candidates for broadening.\n"
        "4. Draft the new page title and markdown "
        "content based on the transcript.\n"
        "5. Call `clinical_reviewer(page_title, "
        "page_content)`. Read the response.\n"
        "6. If the reviewer raised concerns, rewrite the "
        "content addressing them, then call "
        "`clinical_reviewer` again. Up to 3 cycles.\n"
        "7. Call `create_page` (new) or `update_page` "
        "(broadening an existing page using its real "
        "state_id) with the vetted content.\n"
        "8. Call `update_wiki` to rewrite the wiki's "
        "markdown so the table of contents links to the "
        "page using `Page:<state_id>` with the real ID "
        "returned by `create_page`.\n\n"
        "Important habits:\n"
        "- Pages should be DISTILLED clinical summaries "
        "— facts organized into concise prose — not "
        "verbatim dumps of the transcript.\n"
        "- Always include a brief safety footer noting "
        "that the page is a knowledge-base summary, not "
        "individualized medical advice.\n"
        "- Use `Page:<state_id>` and "
        "`Transcript:<state_id>` URIs liberally so "
        "readers can follow links by calling the "
        "referenced type's `get` method with the "
        "embedded state ID.\n"
        "- Err on the side of fewer, broader pages."
    ),
)


@librarian.tool
async def get_wiki(
    context: WorkflowContext,
    run_context: RunContext[LibrarianDeps],
) -> dict:
    """Read the wiki's current name, description, and
    markdown content."""
    state = await Wiki.ref(
        run_context.deps.wiki_id,
    ).get(context)
    return {
        "name": state.name,
        "description": state.description,
        "content": state.content,
    }


@librarian.tool
async def update_wiki(
    context: WorkflowContext,
    run_context: RunContext[LibrarianDeps],
    content: str,
) -> None:
    """Replace the wiki's markdown body. Put the table of
    contents, cross-references, and any structure directly
    in this markdown. Link to pages with `Page:<state_id>`
    URIs."""
    await Wiki.ref(
        run_context.deps.wiki_id,
    ).update(
        context,
        content=content,
    )


@librarian.tool
async def get_page(
    context: WorkflowContext,
    run_context: RunContext[LibrarianDeps],
    page_id: str,
) -> dict:
    """Read a page's title and markdown content."""
    state = await Page.ref(page_id).get(context)
    return {
        "title": state.title,
        "content": state.content,
    }


@librarian.tool
async def update_page(
    context: WorkflowContext,
    run_context: RunContext[LibrarianDeps],
    page_id: str,
    title: str,
    content: str,
) -> None:
    """Replace a page's title and markdown body. Use this to
    rename a page as its scope broadens (e.g., a page about
    the steam engine becoming "History of Inventions"), or
    to rewrite its content to incorporate new material."""
    await Page.ref(page_id).update(
        context,
        title=title,
        content=content,
    )


@librarian.tool
async def create_page(
    context: WorkflowContext,
    run_context: RunContext[LibrarianDeps],
    title: str,
    content: str,
) -> str:
    """Create a new page with the given title and markdown
    content. Returns the new page's state ID, which you
    should link to from the wiki's markdown as
    `Page:<state_id>`."""
    page, _ = await Page.create(
        context,
        title=title,
        content=content,
        owner_id=run_context.deps.owner_id,
    )
    return page.state_id


REVIEW_PROMPT_TEMPLATE = (
    "You are a clinical safety reviewer. Read the "
    "draft clinical reference page below and identify:\n"
    "- Drug dose inaccuracies\n"
    "- Missing contraindications\n"
    "- Renal / hepatic dosing concerns\n"
    "- Dangerous omissions\n"
    "- Outdated guidance\n\n"
    "If the page is acceptable, say so plainly. "
    "Otherwise, list specific concerns. Be concise.\n\n"
    "PAGE TITLE: {page_title}\n\n"
    "PAGE CONTENT:\n{page_content}"
)


async def _post_review(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    timeout: float,
) -> str:
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 400,
                "temperature": 0.1,
            },
        )
        resp.raise_for_status()
        data = resp.json()
    return data["choices"][0]["message"]["content"]


async def _call_medgemma_reviewer(
    page_title: str,
    page_content: str,
    *,
    endpoint_id: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> str:
    """Call the clinical reviewer for a draft page. Tries
    MedGemma on RunPod first (production path); on timeout or
    error, falls back to the TokenRouter gateway with a
    clinical-safety system prompt so the librarian never
    deadlocks on a flaky reviewer endpoint.

    Pulled out of the Pydantic AI tool wrapper so it can be
    unit tested directly without the full agent harness."""
    endpoint_id = (
        endpoint_id
        if endpoint_id is not None
        else os.environ.get("RUNPOD_MEDGEMMA_ENDPOINT_ID", "")
    )
    api_key = (
        api_key
        if api_key is not None
        else os.environ.get("RUNPOD_API_KEY", "")
    )
    model = (
        model
        if model is not None
        else os.environ.get(
            "RUNPOD_MEDGEMMA_MODEL", "google/medgemma-4b-it"
        )
    )

    review_prompt = REVIEW_PROMPT_TEMPLATE.format(
        page_title=page_title,
        page_content=page_content,
    )

    # Primary path: MedGemma on RunPod.
    if endpoint_id and api_key:
        try:
            text = await _post_review(
                base_url=(
                    f"https://api.runpod.ai/v2/{endpoint_id}/openai/v1"
                ),
                api_key=api_key,
                model=model,
                prompt=review_prompt,
                timeout=15.0,
            )
            logger.info(
                "clinical_reviewer: served by MedGemma on RunPod"
            )
            return text
        except Exception as e:
            logger.warning(
                "clinical_reviewer: MedGemma on RunPod failed "
                "(%s); falling back to TokenRouter gateway",
                e,
            )

    # Fallback path: TokenRouter gateway with a strong general
    # model under a clinical-safety prompt. Architecture is
    # identical (HTTP, OpenAI-compatible) so any sponsor's
    # gateway can serve as the reviewer.
    tr_key = os.environ.get("TOKEN_ROUTER_API_KEY", "")
    tr_base = os.environ.get(
        "TOKEN_ROUTER_BASE_URL", "https://api.tokenrouter.com/v1"
    )
    tr_model = os.environ.get(
        "REVIEWER_FALLBACK_MODEL", "openai/gpt-5.2"
    )
    if not tr_key:
        return (
            "clinical_reviewer is NOT CONFIGURED. Treat this as "
            "if no review occurred."
        )

    try:
        text = await _post_review(
            base_url=tr_base,
            api_key=tr_key,
            model=tr_model,
            prompt=review_prompt,
            timeout=30.0,
        )
        logger.info(
            "clinical_reviewer: served by TokenRouter fallback (%s)",
            tr_model,
        )
        return text
    except Exception as e:
        return (
            f"clinical_reviewer error: {e!r}. Treat as no review."
        )


@librarian.tool
async def clinical_reviewer(
    context: WorkflowContext,
    run_context: RunContext[LibrarianDeps],
    page_title: str,
    page_content: str,
) -> str:
    """Submit a draft clinical page to MedGemma (a
    clinical-tuned LLM hosted on RunPod) for safety
    review. Returns the reviewer's feedback as natural
    language — concerns to address, missing safety info,
    inaccuracies, etc. Call this BEFORE `update_page` or
    `create_page` on any page that contains clinical
    content (drug doses, contraindications, differentials,
    treatment guidelines, monitoring)."""
    return await _call_medgemma_reviewer(page_title, page_content)


class UserServicer(User.Servicer):
    """Servicer for the per-user state machine; entry point to
    the Wiki knowledge base."""

    async def create_wiki(
        self,
        context: TransactionContext,
        request: UserCreateWikiRequest,
    ) -> UserCreateWikiResponse:
        """Create a new Wiki, record it on the user under
        the given name, and kick off its ingest workflow."""
        owner_id = (
            context.auth.user_id if context.auth is not None and
            context.auth.user_id is not None else ""
        )
        wiki, _ = await Wiki.create(
            context,
            name=request.name,
            description=request.description,
            owner_id=owner_id,
        )
        self.state.wikis[request.name] = wiki.state_id
        return UserCreateWikiResponse(wiki_id=wiki.state_id)

    async def list_wikis(
        self,
        context: ReaderContext,
    ) -> UserListWikisResponse:
        """List every wiki owned by this user."""
        wikis: list[WikiSummary] = []
        for name, wiki_id in self.state.wikis.items():
            state = await Wiki.ref(wiki_id).get(context)
            wikis.append(
                WikiSummary(
                    wiki_id=wiki_id,
                    name=name,
                    description=state.description,
                )
            )
        return UserListWikisResponse(wikis=wikis)


class WikiServicer(Wiki.Servicer):
    """Servicer for an individual Wiki: a markdown body plus
    title and description metadata, and the librarian
    `ingest` workflow that folds transcripts into it."""

    def authorizer(self):
        return allow_if(any=[_caller_is_owner, is_app_internal])

    async def create(
        self,
        context: WriterContext,
        request: Wiki.CreateRequest,
    ) -> None:
        self.state.name = request.name
        self.state.description = request.description
        self.state.owner_id = request.owner_id
        await self.ref().schedule().ingest(context)

    async def get(
        self,
        context: ReaderContext,
    ) -> Wiki.GetResponse:
        return Wiki.GetResponse(
            name=self.state.name,
            description=self.state.description,
            content=self.state.content,
        )

    async def update(
        self,
        context: WriterContext,
        request: Wiki.UpdateRequest,
    ) -> None:
        self.state.content = request.content

    async def add_transcript(
        self,
        context: TransactionContext,
        request: Wiki.AddTranscriptRequest,
    ) -> WikiAddTranscriptResponse:
        """Create a new Transcript belonging to this Wiki and
        record it as pending ingestion on the Wiki."""
        transcript, _ = await Transcript.create(
            context,
            messages=list(request.messages),
            owner_id=self.state.owner_id,
        )
        self.state.transcripts[transcript.state_id] = False
        return WikiAddTranscriptResponse(
            transcript_id=transcript.state_id,
        )

    @classmethod
    async def ingest(
        cls,
        context: WorkflowContext,
    ) -> None:
        """Librarian workflow: watch this Wiki's transcripts
        map for pending entries, run the LLM librarian on
        each to fold it into the wiki's markdown and into
        Pages, then mark the transcript ingested."""
        wiki = Wiki.ref()
        wiki_id = wiki.state_id
        initial_state = await wiki.read(context)
        owner_id = initial_state.owner_id

        async for _ in context.loop("Ingest loop"):

            async def find_pending_transcript() -> str | bool:
                state = await wiki.read(context)
                for transcript_id, ingested in state.transcripts.items():
                    if not ingested:
                        return transcript_id
                return False

            transcript_id = await until(
                "Pending transcript",
                context,
                find_pending_transcript,
                type=str,
            )

            transcript = await Transcript.ref(transcript_id).get(context)
            conversation = json.dumps(
                [message.model_dump() for message in transcript.messages],
                indent=2,
            )

            prompt = (
                "Ingest this conversation transcript into "
                "the wiki. The transcript is provided below "
                "as a JSON array of {role, content} "
                f"messages:\n\n{conversation}"
            )
            log_prefix = (
                f"librarian[wiki={wiki_id} "
                f"transcript={transcript_id}]"
            )

            async def run_librarian() -> str:
                async with librarian.iter(
                    context,
                    prompt,
                    deps=LibrarianDeps(
                        wiki_id=wiki_id,
                        owner_id=owner_id,
                    ),
                ) as run:
                    async for node in run:
                        _log_librarian_node(log_prefix, node)
                assert run.result is not None
                return str(run.result.output)

            try:
                await at_most_once(
                    f"Ingest {transcript_id}",
                    context,
                    run_librarian,
                    type=str,
                )
            except asyncio.CancelledError:
                # Explicitly propagate cancellation so the workflow can
                # be stopped i.e. during the test teardown.
                raise
            except:
                import traceback
                traceback.print_exc()
                # TODO: better error handling, i.e., some errors might
                # be retryable and others perhaps we just skip this
                # transcript as we are currently doing?

            async def mark_ingested(state):
                state.transcripts[transcript_id] = True

            await wiki.write(context, mark_ingested)


class PageServicer(Page.Servicer):
    """Servicer for an individual Page: a markdown body with
    a title."""

    def authorizer(self):
        return allow_if(any=[_caller_is_owner, is_app_internal])

    async def create(
        self,
        context: WriterContext,
        request: Page.CreateRequest,
    ) -> None:
        self.state.title = request.title
        self.state.content = request.content
        self.state.owner_id = request.owner_id

    async def get(
        self,
        context: ReaderContext,
    ) -> Page.GetResponse:
        return Page.GetResponse(
            title=self.state.title,
            content=self.state.content,
        )

    async def update(
        self,
        context: WriterContext,
        request: Page.UpdateRequest,
    ) -> None:
        self.state.title = request.title
        self.state.content = request.content


class TranscriptServicer(Transcript.Servicer):
    """Servicer for an individual Transcript (raw conversation
    transcript)."""

    def authorizer(self):
        return allow_if(any=[_caller_is_owner, is_app_internal])

    async def create(
        self,
        context: WriterContext,
        request: Transcript.CreateRequest,
    ) -> None:
        self.state.messages = list(request.messages)
        self.state.owner_id = request.owner_id

    async def get(
        self,
        context: ReaderContext,
    ) -> Transcript.GetResponse:
        return Transcript.GetResponse(
            messages=list(self.state.messages),
        )

    async def update(
        self,
        context: WriterContext,
        request: Transcript.UpdateRequest,
    ) -> None:
        self.state.messages = list(request.messages)
