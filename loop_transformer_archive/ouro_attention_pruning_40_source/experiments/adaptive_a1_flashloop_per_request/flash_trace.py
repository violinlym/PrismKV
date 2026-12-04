def logical_trace(row):
    """Reconstruct spare BF16 tail slots for records from existing workers."""
    prompt = row['prompt_tokens']
    tail = prompt - max(0, (prompt - 64) // 64 * 64)
    capacity = tail
    dense_per_token = row['kv_trace'][0]['full_bytes'] // prompt
    for step, record in enumerate(row['kv_trace']):
        if step:
            tail += 1
            if tail > capacity:
                capacity = min(128, max(tail, capacity + 16))
            if tail >= 128:
                tail -= 64
                capacity = min(capacity, tail + 16)
        spare = (capacity - tail) * dense_per_token
        if 'reserved_payload_bytes' in record:
            assert record['reserved_payload_bytes'] == spare
            yield record
        else:
            assert record['payload_bytes'] >= spare
            yield dict(record, payload_bytes=record['payload_bytes'] - spare,
                       reserved_payload_bytes=spare)
