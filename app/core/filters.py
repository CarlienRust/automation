from qdrant_client.http.models import Filter, FieldCondition, MatchValue

def build_history_filter(client_id=None, location=None, persona=None, feedback=None, validated=None, source=None):
    must = []
    if client_id:
        must.append(FieldCondition(key="client_id", match=MatchValue(value=client_id)))
    if location:
        must.append(FieldCondition(key="location", match=MatchValue(value=location)))
    if persona:
        must.append(FieldCondition(key="persona", match=MatchValue(value=persona)))
    if feedback:
        must.append(FieldCondition(key="feedback", match=MatchValue(value=feedback)))
    if validated is not None:
        must.append(FieldCondition(key="validated", match=MatchValue(value=validated)))
    if source:
        must.append(FieldCondition(key="source", match=MatchValue(value=source)))
    return Filter(must=must) if must else None

def build_faq_filter(category=None):
    if category:
        return Filter(must=[FieldCondition(key="category", match=MatchValue(value=category))])
    return None
