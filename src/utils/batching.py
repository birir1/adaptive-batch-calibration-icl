def create_batches(items, batch_size):
    """
    items: list or pandas Series
    """
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]
