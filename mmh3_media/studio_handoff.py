"""Durable top-level handoff. The next prompt carries only the project key."""
import uuid
from . import long_video_ui as studio
from .errors import MMH3ResourceError
from .validation_policy import PROMPT_POLICY_KEY, current_policy


def reserve_handoff(ledger, job_id, lease_id):
    token = f"{job_id}:{lease_id}"
    previous = ledger['studio'].get('handoff')
    if previous and previous.get('token') == token:
        return None
    value = dict(token=token, prompt_id=str(uuid.uuid4()), state='pending', validation_policy=current_policy())
    ledger['studio']['handoff'] = value
    return dict(value)


async def submit_handoff(server, directory, project, handoff):
    import execution
    prompt = {'1': {'class_type': 'MMH3LongVideoStudioStep', 'inputs': {
        'project': project, 'auto_continue': True, 'assemble': False}}}
    try:
        valid = await execution.validate_prompt(handoff['prompt_id'], prompt, None)
        if not valid[0]:
            raise MMH3ResourceError('Studio handoff validation failed: ' + str(valid[1]))
        with studio.lock_project(directory):
            ledger = studio.read(directory)
            current = ledger['studio'].get('handoff')
            if current != handoff:
                return
            # PromptQueue.put is synchronous; persist the intent before enqueue.
            current['state'] = 'queued'
            studio.store(directory, ledger)
            number = server.number
            server.number += 1
            extra_data = {PROMPT_POLICY_KEY: handoff.get('validation_policy') or current_policy()}
            server.prompt_queue.put((number, handoff['prompt_id'], prompt, extra_data, valid[2], {}))
    except Exception as exc:
        with studio.lock_project(directory):
            ledger = studio.read(directory)
            current = ledger['studio'].get('handoff')
            if current and current['prompt_id'] == handoff['prompt_id']:
                current.update(state='failed', error=str(exc))
                studio.store(directory, ledger)


def schedule_handoff(directory, project, handoff):
    import asyncio
    from server import PromptServer
    server = PromptServer.instance
    asyncio.run_coroutine_threadsafe(submit_handoff(server, directory, project, handoff), server.loop)


def claim_handoff(ledger, prompt_id):
    handoff = ledger['studio'].get('handoff')
    if not handoff or handoff.get('state') in {'claimed', 'failed', 'recovered'}:
        return
    if handoff['prompt_id'] != str(prompt_id):
        raise MMH3ResourceError('Studio continuation is reserved by another prompt; use recover if interrupted')
    handoff['state'] = 'claimed'
