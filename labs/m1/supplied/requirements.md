# Six requirements

Quayside is a parcel delivery company. Its teams already call a large hosted language model through an API, with a prompt for each job. Farah, the engineering manager, has six requirements on her list and one question for each: what do we change?

For each requirement, choose one fix:

| Fix | What it changes |
|---|---|
| `prompting` | The instructions and examples the model is given |
| `retrieval` | The documents that are searched and put in front of the model |
| `tool` | A system the model can ask for live data or an action |
| `classifier` | A small model trained to return one label from a fixed list |
| `fine-tuning` | The model itself, by training it on examples of the input with the right output |

Each requirement comes with what the current system answered and what the team wants.

## R1. Answer questions about the compensation policy

Customers ask what they can claim when a parcel is late or damaged. The policy is a 40-page document, and the claims team revises it every quarter.

- **Asked:** "My parcel was nine days late. Can I still claim?"
- **The current system answered:** "Claims must be made within 14 days of the delivery date, so yes, you can claim."
- **Wanted:** the answer from this quarter's policy, which gives 30 days and a different rule for international parcels.

Farah's first thought: "Can we train it on our policy documents?"

## R2. Tell a customer where their parcel is

- **Asked:** "Where is parcel QS-4471-8820?"
- **The current system answered:** "Your parcel is out for delivery and should arrive today."
- **Wanted:** the real status. The parcel was still at the depot. The status of every parcel is held by the `tracking-api` service.

## R3. Send each incoming message to the right queue

About 40,000 customer messages arrive a day. Each goes to one of five queues: claims, address change, delivery status, billing or other. Two years of messages with the queue an agent chose are on file.

- **Message:** "I moved last week, please send it to my new flat."
- **The current system answered:** `address change`, which is right. It took 1.2 seconds, and the monthly bill for this one job is the largest on the team.
- **Wanted:** the same label in under 50 milliseconds, at a cost the team can pay at this volume.

## R4. Draft replies in the house style

Agents send about 300 written replies a day. The model writes a draft and the agent reads it before sending. The style guide has three rules: apologise only when Quayside was at fault, stay under 80 words, and never promise a delivery date.

- **The current system, with a plain prompt, answered:** "We are so sorry! Your parcel will certainly arrive tomorrow."
- **The team then tried:** a prompt with the three rules and two example replies. Ines read 50 drafts and all 50 followed the rules.
- **Wanted:** drafts that follow the three rules.

## R5. Give the first read of an incident

When a service keeps restarting, the on-call engineer spends the first twenty minutes reading events and logs. The team wants a first read: given that evidence, name the cause and the service, list the evidence lines relied on, and say so when the evidence is not enough. The answer must be JSON with fixed fields. The evidence may not leave the company, so the model has to be small enough to run on the team's own machines.

- **The team tried:** a small model that runs locally, with a long prompt and eight worked examples.
- **The current system answered, in many cases:** "The cause is that the container is restarting." That is the symptom, not the cause. Some answers were not valid JSON.
- **On file:** several hundred past incidents, each with the answer Ines reviewed.
- **Wanted:** the cause, the evidence and the format, every time, from the small model.

## R6. Turn drivers' delivery notes into records

Drivers type about 60,000 short notes a day, such as "left w/ neighbour no 14, gate code needed nxt time". Each note must become a record with fixed fields: the outcome, who took the parcel, where it was left and any follow-up.

- **The team tried:** the large hosted model with a prompt that holds 20 worked examples. The records are right, and those 20 examples are sent with every note, so the bill is too high.
- **With a short prompt, the current system answered:** a record with the follow-up field missing.
- **On file:** 5,000 notes with records corrected by hand.
- **Wanted:** the right record for every note, at a cost the team can pay.
