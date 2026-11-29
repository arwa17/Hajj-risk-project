# Offline-only subset of original g5.py
def _accepted_call(call):
    if not call.get('model_version') or not call.get('attempts'):
        return False
    last = call['attempts'][-1]
    usage = last.get('usage') or {}
    return (last.get('status') == 'STOP' and last.get('finish_reason') == 'STOP'
            and isinstance(usage.get('prompt_tokens'), int)
            and isinstance(usage.get('candidates_tokens'), int))
