"""Explicit schema backend. Select a new inference output/cache path for this backend."""
import json
from io import BytesIO
from ads_nav.vision import LocalSocialNavigationVLM, parse_structured_response, ModelOutputError

PROMPT = '''Return only a JSON object with exactly these six keys:
active_group: true, false, or null.
interaction_type: conversation, photography, group_activity, independent_people, or unknown.
people_count: a nonnegative integer or null.
interactions: an array of social relationship objects, NOT a person or activity inventory.
caption: one factual sentence.
explanation: one concise public justification.
Every relationship object must have exactly type, participants, uncertain.
Group type MUST be conversation, photography, or group_activity ONLY.
Never put unknown, independent_people, walking, or standing in a group type.
Use interactions: [] when no supported relationship can be identified.
Participants MUST be exact roster ID strings such as "Agent1", never numbers such as 1.
A roster entry may represent multiple people. Only associate IDs when supported
by the image and qualitative roster positions. Do not group people based on proximity.
If the relationship type is visible but participant association is unclear, use
participants: [] and uncertain: true. Resolved groups must represent at least two people.
If active_group is false, interactions MUST be []. If uncertain, use null.
Do not invent relationships. No Markdown fences, extra keys, or private reasoning.
Example of independent people:
{"active_group":false,"interaction_type":"independent_people","people_count":2,"interactions":[],"caption":"Two people walk separately.","explanation":"No shared social interaction is clearly visible."}
The roster is annotation assisted input, not an independent visual prediction.
'''


class NavigationModel(LocalSocialNavigationVLM):
    def predict_context(self, image_bytes, roster):
        from PIL import Image
        with Image.open(BytesIO(image_bytes)) as opened:
            image=opened.convert('RGB')
        prompt=PROMPT+'\nRoster: '+json.dumps(roster)
        last=None
        for attempt in range(2):
            response=self._generate(image,prompt,512)
            try:
                value=parse_structured_response(response,{r['agent_id'] for r in roster})
                counts={r['agent_id']:r['people_count'] for r in roster}
                if any(not g['uncertain'] and sum(counts[i] for i in g['participants'])<2 for g in value['interactions']):
                    raise ModelOutputError('Resolved group must represent at least two people',response)
                value.update(raw_response=response,prompt_version='explicit-context/1',
                             association_source='image_and_qualitative_annotation_roster')
                return value
            except ModelOutputError as error:
                last=error
                prompt=PROMPT+'\nRoster: '+json.dumps(roster)+'\nYour previous output failed validation: '+str(error)+'. Produce a corrected JSON object from the image. Do not guess missing associations.'
        raise last
