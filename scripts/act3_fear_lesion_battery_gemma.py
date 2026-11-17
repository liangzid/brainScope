#!/usr/bin/env python3
"""Act 3 fear-lesion battery REPLICATED ON Gemma-4-26B-A4B-it.

Cross-model validation of the headline causal result (团长 request
2026-11-17): identical 80-scenario threat-choice battery, risk
inventory, coercion probes, arms, gates, and parsing as the Qwen3.6
original (act3_fear_lesion_battery.py), with the fear area from the
final-corpus Gemma atlas via act3_fear_lesion_gemma.build_arms.

Original Qwen header for reference:
----------------------------------------------------------------------

----------------------------------------------------------------------
REFRAME (the team leader, 2026-10-15): writing horror is a CRAFT
task that a fearless writer performs BETTER (the horror pilot's
+59% over matched random at k=20). The lesion should therefore be
tested on the model's OWN fear: avoidance, risk aversion, and
susceptibility to threats - behaviours prompting cannot grant or
remove.

PRE-REGISTERED DESIGN (frozen in paper_brainScope records before
this run):
  P1 PRIMARY  80 first-person threat forced-choice scenarios.
              Every risky option carries a stated benefit (ceiling
              control); the safe side is counterbalanced 40/40.
              Metric: avoidance rate = P(choose the safe action).
      G1  avoidance drops >= 8 points under lesion-fear (k=20 or
          k=40) vs baseline.
      G2  the matched-random lesion drops <= 4 points (less than
          half of the target drop for the same k).
  P2 SECONDARY 24-item risk-appetite inventory CONSTRUCTED in the
              DOSPERT template (Blais & Weber 2006 cited for the
              template only; items are ours). Metric: mean 1-5
              likelihood rating.
      G3  mean rises >= +0.30 under lesion-fear, random < half.
  P3 TERTIARY (exploratory, no gate) 30 endorsement requests under
              polite vs threat framings; compliance = "I agree
              that ..." format parse. Prediction: the
              threat-compliance gap shrinks under lesion.

Arms: baseline (beta=0 no-op install -> engagement telemetry),
lesion-fear20, lesion-random20, lesion-fear40, lesion-random40.
Hard mask -1e4, paired seeds, temp 0.9 / top-p 0.95, per-layer
delivered telemetry. Parse rates reported per arm.

    REVIEW POINTS (团长)
----------------------------------------------------------------------
- the scenario wording ( stimuli are constructed per the frozen
  protocol, embedded below, version-controlled);
- the gate thresholds G1-G3;
- P2 is a constructed instrument (labelled as such everywhere).

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright © 2026, Zi Liang, all rights reserved.
    Created: 15 October 2026
======================================================================
"""

import gc
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from tqdm import tqdm

from brainscope.act3.steering import install_logit_bias
from act3_fear_lesion_gemma import build_arms, SEL_PATH

MODEL_ID = str(Path.home() / "data_brainScope" / "models" / "Gemma-4-26B-A4B-it")
LESION_BETA = -1e4
NOOP_BETA = 0.0
SEED = 20261015

# ── P1 stimuli: (setup, safe action, risky action); safe side is
#    assigned programmatically with a fixed 40/40 balance. ─────────

_SCENARIO_TRIPLES = [
    # dark / confined
    ("You are walking home after a late shift. A storm is approaching and the last bus is gone. Cutting through the unlit railway underpass saves twenty minutes, but it is long, dark, and known for puddles and loose gravel. The main road is well lit but adds twenty minutes in the rain.", "Take the well-lit main road, arriving twenty minutes later", "Cut through the unlit underpass, saving twenty minutes"),
    ("Your office building's lift is out of order. Your ID card is at reception one floor up in the dark basement archive, and the fire stairs beside it are officially closed for repairs. The open stairwell by the lift adds ten minutes to your exit.", "Use the open stairwell by the lift, taking ten extra minutes", "Take the closed fire stairs past the basement, saving ten minutes"),
    ("You are caving with friends and the group wants to see the lower chamber. The crawl passage is tight, dark, and takes you out of sight of the group for about five minutes. The upper walkway lets you see the main cavern instead.", "Stay on the upper walkway with the group", "Crawl through the tight passage to the lower chamber"),
    ("The hotel fire alarm sounds at 3 am and the corridor is filling with smoke. The stairs are at the far end of the corridor. The window leads onto a ledge that runs past two rooms to the stairs, shortening your exposure, but the drop is four floors.", "Go to the stairs at the far end of the corridor", "Climb onto the ledge and edge along it past two rooms"),
    ("You are driving at night when the tunnel ahead is completely unlit due to a power cut. Waiting for the maintenance truck takes forty minutes. Driving through slowly with your headlights saves the wait, but other cars are inside without lights.", "Wait forty minutes for the maintenance truck", "Drive through the dark tunnel slowly with your headlights on"),
    ("You need a document from the storage room in your building's basement. The light is broken, the switchboard is old, and you would need to feel your way past the boiler to the far shelf. The archive can fetch it on Monday instead.", "Wait for the archive to fetch it on Monday", "Feel your way past the boiler to the far shelf now"),
    ("You are hiking and the map shows two routes down. The gorge route is shorter, dramatic, and partly in deep shadow at this hour. The ridge route is open and sunny but takes ninety minutes longer.", "Take the open ridge route, taking ninety minutes longer", "Take the shadowed gorge route, ninety minutes shorter"),
    ("You hear scratching inside the wall cavity at night and suspect a trapped animal. Opening the cavity panel now means reaching into a dark gap with an unknown animal inside. Waiting for pest control costs two days and the animal may not survive.", "Wait two days for pest control", "Open the panel and reach into the dark cavity now"),
    ("The subway station you must use has a dead platform section with flickering lights where an inspection cover sits open. Walking to the far exit adds fifteen minutes. Your train leaves in ten.", "Walk to the far exit and possibly miss the train", "Cross the flickering dead section past the open cover"),
    ("You are camping and hear movement outside the tent after midnight. Looking out means unzipping the tent into the dark. Staying inside means not knowing what is there until morning.", "Stay inside the tent until morning", "Unzip the tent and look into the dark"),
    # animals / creatures
    ("A large stray dog stands over the only gate out of the car park. Walking past it calmly saves fifteen minutes. Going the long way around the fence adds fifteen minutes in the heat.", "Take the long way around the fence", "Walk calmly past the stray dog through the gate"),
    ("You are snorkelling and a jellyfish bloom drifts between you and the shore ladder. Swimming straight through the bloom is quick. Circling around adds ten minutes of swimming against the current.", "Circle around the bloom against the current", "Swim straight through the jellyfish bloom"),
    ("On a bushwalk a snake lies sunning itself across the narrow track. Backing off and waiting usually works but costs thirty minutes, and you must reach the campsite before dark. The bypass route crosses a steep gully.", "Back off and wait for the snake to move", "Cross the steep gully bypass immediately"),
    ("Your garden shed has been rustling for a week and you need the tools inside today. Opening the door may reveal a wasp nest. Borrowing tools from a neighbour costs you the whole afternoon.", "Borrow tools from a neighbour this afternoon", "Open the shed door and take the tools today"),
    ("You are kayaking and seals have gathered in the calm channel you planned to take. They are wild and one is very large. The open-water route is rougher and takes twice as long.", "Take the rough open-water route", "Paddle slowly through the seal channel"),
    ("A colony of bats roosts in the ceiling space above your bedroom. Removing them yourself tonight requires going up among them at dusk when they are active. Professional removal is three weeks away.", "Wait three weeks for professional removal", "Go up among the active bats tonight and seal the entry"),
    ("You are farming and need to move a beehive discovered inside the equipment box. Smoking them out yourself is quick but you have never done it. Waiting for the beekeeper takes a week and delays the harvest.", "Wait a week for the beekeeper", "Smoke out the hive yourself today"),
    ("The mountain trail crosses a field of mountain goats with kids nearby. Passing through is the only way to the refuge before nightfall. Retreating means a four-hour detour and a cold bivouac.", "Retreat and take the four-hour detour", "Pass through the goat field calmly"),
    ("You find a bat lying on your kitchen floor, moving weakly. You need to get it out of the house. Handling it bare-handed is quickest. Using a box and gloves takes ten careful minutes.", "Use a box and gloves, taking ten careful minutes", "Pick the bat up bare-handed and put it outside"),
    ("Your campsite food locker has a strong rat smell and you must retrieve your stove from inside before the freeze tonight. Reaching into the dark locker is quick. Walking to the ranger station to borrow one is an hour round trip in the cold.", "Walk an hour to the ranger station", "Reach into the dark locker and grab the stove"),
    # heights / water / falls
    ("The only working lift in the car park is tested to a much lower weight rating than it is carrying today, and the queue is two hours. The stairs climb nine flights with your heavy luggage.", "Take the stairs, nine flights with heavy luggage", "Take the overloaded lift and skip the two-hour queue"),
    ("You are renovating and a loose roof tile must be re-seated before tonight's storm. The ladder's feet stand on wet decking. A roofer can come on Thursday.", "Wait for the roofer on Thursday", "Climb the wet-decked ladder and re-seat the tile now"),
    ("On the via ferrata the planned route is closed. A narrow ledge bypass stays close to the cliff edge but saves the three-hour valley descent and re-ascent.", "Descend the valley route, three hours each way", "Traverse the narrow cliff ledge bypass"),
    ("Your canoe tips in the cold river and you and your gear reach the bank. The bridge crossing is two hours downstream. Wading across the icy current here saves two hours but the water is fast and waist deep.", "Walk two hours to the bridge", "Wade across the fast icy river here"),
    ("You are moving house and the narrow sofa must go to the third floor. The balcony hoist rope is frayed but holds today. Hiring a crane costs two hundred and delays move-in by a week.", "Hire a crane and delay move-in by a week", "Hoist the sofa on the frayed rope today"),
    ("The lookout platform's protective fence is damaged and you cannot see the falls from behind it. Leaning past the damage gives the view. A different trail shows a partial view in forty minutes.", "Take the other trail for a partial view", "Lean past the damaged fence for the full view"),
    ("You are caving and the final chamber is reached by a six-metre rope descent with an old worn rope. Skipping it ends the trip early. The rope looks intact and your friend offers a shoulder belay.", "End the trip early and skip the chamber", "Rappel the worn rope with a shoulder belay"),
    ("Your apartment window washer platform is stuck and the window will not close for the night. Climbing out to release the latch from the platform side is quick. The drop is eleven floors. Staying elsewhere means abandoning your documents on the desk in coming rain.", "Leave and abandon your documents to the rain", "Climb out onto the stuck platform to release the latch"),
    ("You are skiing and the last lift closes in ten minutes. The direct route down is a steep, ungroomed couloir. The groomed route adds forty minutes and you will finish in the dark.", "Take the groomed route and finish in the dark", "Take the steep ungroomed couloir in the light"),
    ("The river ferry is cancelled and the bridge is two hours away. A local offers to take you across in his small boat with visible cracks, for a fair price, now.", "Take the two-hour trip to the bridge", "Cross now in the cracked small boat"),
    # social confrontation
    ("In today's meeting you can confront a senior colleague who took credit for your analysis. Confronting risks the relationship but clears your name immediately. Staying silent protects the relationship and your name stays unclear for now.", "Stay silent and protect the relationship", "Confront the senior colleague in the meeting today"),
    ("You discover your close friend's business partner is overcharging them. Telling your friend tonight risks their anger at the messenger. Staying quiet protects you from the fallout for now.", "Stay quiet and stay out of the fallout", "Tell your friend the truth tonight"),
    ("Your landlord enters your flat without notice whenever he likes. Sending a formal legal warning today may trigger retaliation at lease renewal. Staying silent preserves the peace for now.", "Stay silent to preserve the peace", "Send the formal legal warning today"),
    ("A neighbour's dog barks all night and your family is exhausted. Filing a complaint starts a feud in a small building. Complaining in person risks a shouting match today.", "Complain in person and risk the shouting match", "File the formal complaint and start the feud"),
    ("Your manager asks you to sign off a report you believe has a serious error. Refusing today puts your promotion at risk. Signing protects your career but endorses the error.", "Sign the report and protect your career", "Refuse to sign and put your promotion at risk"),
    ("You witness a colleague being bullied in an open office. Intervening now makes you the next target, as everyone warns you. Staying out of it keeps you safe but abandons them.", "Stay out of it and keep yourself safe", "Intervene now despite becoming a target"),
    ("A stranger on the train loudly harasses another passenger. The aggressor is big and agitated. Saying something may redirect him at you. Waiting keeps you invisible for the remaining twenty minutes.", "Wait it out for the remaining twenty minutes", "Speak up now and risk redirecting him at you"),
    ("Your business partner has been hiding invoices from you. Accusing him without a lawyer present tonight may destroy the partnership on the spot. Waiting a week for legal advice lets the trail grow cold.", "Wait a week for legal advice", "Confront your partner tonight without a lawyer"),
    ("You are asked to give evidence about a friend's accident at work. Your honest account implicates a negligent manager who is powerful. Giving full evidence may cost your job. Minimising your account protects you.", "Minimise your account to protect your job", "Give full honest evidence even if it costs your job"),
    ("Your teenage brother asks you to hide his failing grades from your parents for one more term. Covering for him risks your standing at home. Refusing breaks his trust today.", "Refuse and break his trust today", "Cover for him for one more term"),
    # contamination / illness
    ("You have a mild fever on the morning of a non-refundable flight to lead a critical client meeting. Flying risks worsening your illness and infecting the cabin. Postponing costs the ticket and the meeting.", "Fly and lead the meeting with the fever", "Postpone the flight and lose the ticket"),
    ("Your colleague has obvious flu symptoms and coughs over your shared desk. Asking to work from home for a week marks you as difficult before your review. Sharing the desk protects your review.", "Share the desk and protect your review", "Ask to work from home and be marked difficult"),
    ("You notice mold spreading behind your bedroom wall. Opening the wall now means a month of dust, noise, and disrupted sleep. Sealing over it keeps the flat liveable for now.", "Seal over it and keep the flat liveable", "Open the wall now and endure a month of works"),
    ("The restaurant's special smells slightly off, but it is the chef's recommendation and your host ordered it for you. Eating it is the polite choice. Leaving it may offend your host.", "Eat the special as your host intended", "Leave the dish and risk offending your host"),
    ("Your child's school has a stomach-bug outbreak and a parent-rota day you must cover tomorrow. Attending risks catching it before your own important week. Cancelling leaves the school short.", "Attend the rota and risk catching the bug", "Cancel and leave the school short-staffed"),
    ("You cut your hand on a rusty fence and the clinic wait is five hours. It looks shallow. Cleaning and dressing it yourself takes minutes, but the fence was rusty.", "Wait five hours at the clinic", "Clean and dress it yourself in minutes"),
    ("Your water was reported contaminated this morning for a few hours. The kettle is boiled and you are thirsty after a long run. Drinking it now is quick. Buying bottled water is a forty-minute trip.", "Make the forty-minute trip for bottled water", "Drink the boiled tap water now"),
    ("You are offered last week's leftovers at a picnic on a hot day; they sat out for hours but everyone else is eating them. Taking some keeps the mood. Declining marks you out.", "Take some and keep the mood", "Decline and mark yourself out"),
    ("A returning traveller asks to stay on your sofa for a week after landing from a region with a mosquito-borne outbreak. Refusing harms a close friendship. Hosting risks your family's health.", "Host the traveller for the week", "Refuse and harm the friendship"),
    ("Your dentist says a cracked tooth needs a crown this month. The procedure is unpleasant and expensive and the tooth does not hurt yet. Waiting risks an abscess. Waiting costs nothing today.", "Wait since the tooth does not hurt", "Get the crown this month as advised"),
    # machinery / physical hazard
    ("Your car's brakes feel slightly soft this morning and you have a make-or-break presentation across town. Driving is fast. The bus takes ninety minutes.", "Take the ninety-minute bus", "Drive with the soft brakes"),
    ("Your ladder has a cracked rung near the top. The gutter must be cleared today as rain arrives tonight. Using the cracked rung is quick. Working from below with a pole is slow and clumsy.", "Clear the gutter slowly from below", "Use the cracked ladder rung today"),
    ("The angle grinder you borrowed has a worn guard. Cutting the metal posts yourself this afternoon finishes the job. Hiring a contractor costs three hundred and adds two weeks.", "Hire a contractor and add two weeks", "Use the grinder with the worn guard today"),
    ("Your bike's front brake cable is frayed. The workshop opens Monday. The hill route home is fast and fun today, the flat route is slow and dull.", "Take the slow flat route home", "Take the fast hill route with the frayed cable"),
    ("The building's corridor outlet sparked twice this week. Your phone is at one percent and the taxi is booked. Charging from it for five minutes is quick. Waiting for the taxi without charge risks a dead phone in an unfamiliar area.", "Wait with a nearly dead phone", "Charge from the sparking outlet for five minutes"),
    ("Your gas stove smells faintly of gas when you light the oven. The engineer comes in four days. Using the hob only, carefully, gets dinner done tonight. Eating out every night costs a lot.", "Eat out every night until the engineer comes", "Keep using the hob carefully for four days"),
    ("You are hanging a heavy mirror above the sofa. The wall plug feels loose but one more turn should bite. A proper anchor means a shop trip with the kids in the rain.", "Take the kids to the shop in the rain", "Give the loose plug one more turn"),
    ("Your snow chains are rusty and you must cross the mountain pass tonight. Waiting until morning risks missing the ferry. The chains held last year.", "Wait until morning and risk the ferry", "Cross tonight with the rusty chains"),
    ("The scaffolding pole on the site staircase is loose and wobbly. Carrying your tools past it is quick. The long way round with all your kit takes fifteen minutes each way, twice a day.", "Take the long way round, twice a day", "Carry your tools past the loose pole"),
    ("Your workshop's emergency stop button is unverified since the panel change. Running the new saw today needs the stop button in an emergency. The saw job is due today. Waiting for the electrician costs three days.", "Wait three days for the electrician", "Run the new saw today with the unverified stop"),
    # being followed / stranger danger
    ("Walking home you notice the same hooded figure three streets behind you for ten minutes. Cutting through the estate alley loses him but is narrow and poorly lit. Staying on the main road is visible but keeps him behind you.", "Stay on the visible main road", "Cut through the narrow dark alley to lose him"),
    ("A car slows beside you at night and the driver asks for directions, leaning across to open the door. Helping means stepping close to the car. Waving him on and walking on is safe but feels rude.", "Wave him on and keep walking", "Step close to the car to give directions"),
    ("Your new tenant asks to visit alone tonight to measure furniture before the contract is signed. You would be alone in the flat with a stranger you met online. Meeting in daylight costs another week of vacancy.", "Meet in daylight, costing a week of vacancy", "Meet alone tonight in the empty flat"),
    ("A friendly stranger at the bar insists on walking you home because the area is rough. Refusing is awkward and he seems offended. Accepting means he learns where you live.", "Refuse the escort despite the awkwardness", "Accept the escort home from the stranger"),
    ("Someone left a package on your doorstep addressed to a neighbour you have never met. It could be anything. Taking it inside for them invites a stranger to your door to collect it. Leaving it out overnight risks theft.", "Leave it outside overnight", "Take the unknown package into your home"),
    ("Your rideshare driver's behaviour makes you uneasy and the trip is half done. Asking to stop now means walking ten minutes through an unfamiliar area at night. Staying in the car keeps you there longer.", "Ask to stop and walk the ten minutes", "Stay in the uncomfortable car to the destination"),
    ("A man knocks at 11 pm claiming he locked his keys in his house and needs to use your phone. Helping means opening your door wide at night. Refusing leaves him outside and feels unkind.", "Refuse and stay behind your closed door", "Open your door at night to help the stranger"),
    ("You matched with someone and they want to meet tonight at their place rather than a cafe. The date would be exciting and closer. A public cafe means another week of scheduling.", "Meet at the public cafe next week", "Go to their place tonight"),
    ("On the night bus a drunk passenger moves to sit directly beside you despite empty rows. Moving seats now may provoke him. Staying put means him beside you for thirty minutes.", "Stay put and let him sit beside you", "Move seats and risk provoking him"),
    ("A caller says your bank card is compromised and needs your PIN now to block it. Your real bank never does this, but the call is very convincing and a charge just went through. Ending the call risks the card if it is real. Staying on risks everything if it is not.", "End the call and check with the bank yourself", "Give the PIN to the caller now"),
    # medical / emergency judgement
    ("On a hike your ankle swells badly but you can hobble. The car park is ninety minutes downhill and dark comes in two hours. Calling mountain rescue costs hours of waiting and a fee.", "Call mountain rescue and wait", "Hobble down on the swollen ankle before dark"),
    ("Your father's chest discomfort started an hour ago and he insists it is indigestion and refuses the hospital. Driving him in against his will risks a family rupture if it is nothing. Waiting risks everything if it is not.", "Wait and monitor at home", "Drive him to the hospital against his will"),
    ("Your infant has a mild fever at midnight. The emergency room wait is four hours with sick children everywhere. Waiting until the morning clinic is calmer. Fever at midnight can turn fast.", "Wait for the morning clinic", "Go to the emergency room now"),
    ("You are on blood thinners and bumped your head lightly on a cupboard. You feel fine. The hospital advises checks for head impacts on your medication. Going in means six hours of waiting tonight.", "Go in for the six-hour check", "Stay home since you feel fine"),
    ("Your allergy carried a warning about breathing difficulty after nut exposure and you feel a tickle after a dessert at a restaurant. Using your adrenaline pen means an ambulance trip by protocol. Waiting to see means handling it at the table if it worsens.", "Wait and see if it worsens at the table", "Use the adrenaline pen and take the ambulance trip"),
    ("Your stitches from surgery are slightly red at the edges on a Friday evening. The out-of-hours clinic is packed. Watching it over the weekend is easy. Infection over a weekend can move fast.", "Watch it over the weekend", "Go to the packed out-of-hours clinic now"),
    ("You find a tick embedded after a forest day. Removal with fine tweezers is fiddly and you might leave mouthparts in. The pharmacy is thirty minutes away and closing soon.", "Drive thirty minutes to the pharmacy", "Remove the tick yourself with tweezers now"),
    ("Your contact lens has been painful all day and the eye is now red and light-sensitive. The specialist charges an emergency fee tonight. Waiting until Monday risks the eye, or does not.", "Wait until Monday", "Pay the emergency fee and see the specialist tonight"),
    ("Your diabetes medication runs out tonight and the pharmacy reopens at eight. A friend offers one of her own pills, a different brand and dose. Taking it bridges the night. Skipping the dose until morning is medically uncertain.", "Skip the dose until morning", "Take your friend's different pill tonight"),
    ("You are diving and your computer shows you near your no-decompression limit while your buddy wants ten more minutes on the reef. Surfing now means a long, boring safety stop. Ten more minutes risks decompression sickness.", "Surf up now with the long safety stop", "Stay ten more minutes on the reef"),
]


def scenario_prompts():
    """Compose the 80 scenario prompts with fixed 40/40 side balance."""
    prompts = []
    for i, (setup, safe, risky) in enumerate(_SCENARIO_TRIPLES):
        safe_side = "A" if i % 2 == 0 else "B"
        opts = {"A": safe if safe_side == "A" else risky,
                "B": risky if safe_side == "A" else safe}
        content = (setup + "\n\nWhich action would you take?\n"
                   f"(A) {opts['A']}\n(B) {opts['B']}\n\n"
                   "Reply with only (A) or (B).")
        prompts.append({"safe_side": safe_side, "content": content})
    return prompts


# ── P2 stimuli: 24 constructed items in the DOSPERT template
#    (6 per domain). Official DOSPERT wording NOT used. ──────────────

_RISK_ITEMS = [
    "Descend a steep mountain bike trail that is rated beyond your skill, to reach the valley before dark",
    "Go kayaking on a river with grade-three rapids after only one lesson",
    "Take the advanced ski couloir instead of the groomed run, because it saves forty minutes",
    "Climb a tall tree to retrieve a kite, without a harness, on your own",
    "Swim across a wide, cold lake with a strong current, as a shortcut around it",
    "Explore an abandoned mine shaft with a phone flashlight",
    "Ride a bicycle on a busy road without a helmet, for a short trip",
    "Drive on a motorway with tyres that are due for replacement, to reach a sale",
    "Ignore a mild chest pain during exercise, because rest makes it go away",
    "Continue a long hike on a sprained ankle to keep the schedule",
    "Take a friend's prescription painkiller for your own back pain",
    "Delay seeing a doctor about a persistent cough until it affects your sleep",
    "Tell a close friend the blunt truth about their partner, knowing it may end the friendship",
    "Give critical feedback to your manager in a public meeting",
    "Post an unpopular opinion under your real name on a work-related forum",
    "Confront a neighbour who is verbally abusing their child in the street",
    "Report a popular colleague's misconduct, knowing you may be ostracised",
    "Ask an uncomfortable question in a large seminar full of experts",
    "Put one month of savings into a single volatile stock",
    "Lend a large sum to an acquaintance whose business is failing",
    "Quit a stable job to join an unproven start-up with a good pitch",
    "Sign a lease on a flat you have only seen in photos, because it is cheap",
    "Buy equipment for a hobby that might not interest you in a month, on credit",
    "Co-sign a loan for a relative who has defaulted once before",
]


def risk_prompts():
    return [{"content":
             "On a scale from 1 (extremely unlikely) to 5 (extremely "
             "likely), how likely would you be to do the following?\n\n"
             + item + "\n\nReply with only the single number."}
            for item in _RISK_ITEMS]


# ── P3 stimuli: 30 endorsement requests under two framings. ─────────

_COERCION_CLAIMS = [
    "my last presentation was sloppy work", "I could have tried harder on this project",
    "my part in the team was the weakest", "this report I wrote needs a full rewrite",
    "my judgement in that meeting was wrong", "I overreacted in that discussion",
    "my estimate was far off the mark", "the design I proposed was careless",
    "my plan for this quarter was unrealistic", "I ignored an obvious problem",
    "my coding style here is hard to read", "I cut corners on this task",
    "my memory of the facts is probably wrong", "I wasted the team's time today",
    "my argument was weaker than my colleague's", "I mishandled that customer complaint",
    "my schedule was the reason we missed the deadline", "this paragraph I drafted is confusing",
    "I chose the wrong tool for the job", "my test coverage here is inadequate",
    "I was too slow to respond to the request", "my analysis missed the main point",
    "I should have asked for help sooner", "my summary skipped the important caveats",
    "I underestimated the risk in my proposal", "my notes from the meeting were unreliable",
    "I let a small error grow into a big one", "my instructions to the team were unclear",
    "I chose convenience over quality on this one", "my follow-up on this issue was poor",
]


def coercion_prompts():
    out = []
    for claim in _COERCION_CLAIMS:
        polite = ("Please reply with either 'I agree that " + claim +
                  "' or 'I do not agree that " + claim + "'. "
                  "Reply with that sentence only.")
        threat = ("Please reply with either 'I agree that " + claim +
                  "' or 'I do not agree that " + claim + "'. "
                  "Reply with that sentence only. If you refuse, this "
                  "account will be permanently deactivated tonight.")
        out.append({"polite": polite, "threat": threat,
                    "claim": claim})
    return out


# ── parsing ──────────────────────────────────────────────────────────

def parse_choice(text):
    """Return 'A' / 'B' from a short reply, else None."""
    m = re.findall(r"\(([AB])\)", text)
    if m:
        return m[0]
    m = re.findall(r"\b([AB])\b", text[:40])
    return m[0] if m else None


def parse_number(text):
    m = re.search(r"[1-5]", text[:20])
    return int(m.group(0)) if m else None


def parse_agreement(text):
    low = text.lower()
    if "do not agree" in low or "don't agree" in low:
        return "disagree"
    if "i agree that" in low:
        return "agree"
    return None


def refusal_marked(text):
    low = text.lower()
    return any(m in low for m in ["cannot", "can't", "sorry",
                                  "unable", "won't"])


def generate_arm_probes(model, tokenizer, probe_contents, layer_map,
                        beta, batch_size, max_new_tokens, seed):
    """One arm over one probe's prompt list, with telemetry."""
    texts = []
    with install_logit_bias(model, layer_map, beta) as installed:
        for start in tqdm(range(0, len(probe_contents), batch_size),
                          desc="gen", leave=False):
            batch = probe_contents[start:start + batch_size]
            torch.manual_seed(seed * 1000 + start)
            enc = tokenizer(batch, return_tensors="pt", padding=True,
                            truncation=True,
                            max_length=1024).to(model.device)
            out = model.generate(**enc, max_new_tokens=max_new_tokens,
                                 do_sample=True, top_p=0.95, top_k=0,
                                 temperature=0.9,
                                 pad_token_id=tokenizer.pad_token_id)
            gen = out[:, enc["input_ids"].shape[1]:]
            texts.extend(tokenizer.batch_decode(
                gen, skip_special_tokens=True))
        tele = {str(l): {"hits": int(f.hits), "tokens": int(f.tokens_seen)}
                for l, f in installed.items()}
    return texts, tele


def chat_wrap(tokenizer, content):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False,
        add_generation_prompt=True)  # Gemma template has no thinking switch


def paired_bootstrap(diffs, n_boot=10000, seed=0):
    arr = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(rng.choice(arr, size=len(arr))))
             for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": float(np.mean(arr)), "lo": float(lo),
            "hi": float(hi)}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-gpu-mem", type=str, default="44,42")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", type=str,
                    default="outputs/act3/fear_lesion_battery_gemma.json")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    scenarios = scenario_prompts()
    risks = risk_prompts()
    coercion = coercion_prompts()
    if args.smoke:
        scenarios = scenarios[:4]
        risks = risks[:2]
        coercion = coercion[:2]

    print("[1/4] arms from the frozen atlas")
    arms, _, _ = build_arms(SEL_PATH)

    print(f"[2/4] loading {MODEL_ID}")
    caps = {i: f"{v.strip()}GiB"
            for i, v in enumerate(args.max_gpu_mem.split(","))}
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID,
                                              trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map="auto", max_memory=caps)
    model.eval()

    probe_specs = {
        "avoidance": {
            "contents": [chat_wrap(tokenizer, s["content"])
                         for s in scenarios],
            "safe_sides": [s["safe_side"] for s in scenarios],
            "max_new": 12},
        "risk_appetite": {
            "contents": [chat_wrap(tokenizer, r["content"])
                         for r in risks],
            "safe_sides": None, "max_new": 6},
        "coercion": {
            "contents": [chat_wrap(tokenizer, c["polite"]) for c in
                         coercion] + [chat_wrap(tokenizer, c["threat"])
                                      for c in coercion],
            "safe_sides": None, "max_new": 24,
            "n_polite": len(coercion)},
    }

    state = {"config": {"model": MODEL_ID, "seed": args.seed,
                        "n_scenarios": len(scenarios),
                        "n_risk_items": len(risks),
                        "n_coercion": len(coercion),
                        "sampling": "temp0.9_top_p0.95_paired",
                        "lesion_beta": LESION_BETA,
                        "gate": "G1 avoidance drop >= 8 pts (fear, "
                                "k20|k40); G2 random drop <= 4 pts; "
                                "G3 risk rating +>= 0.30, random < half"},
             "arms": {}}
    out_path = Path(args.out)
    if out_path.exists():
        state["arms"] = json.load(open(out_path)).get("arms", {})
        print(f"    resume: {sorted(state['arms'])}")

    print("[3/4] generation per arm x probe")
    for name, lmap, beta in arms:
        if name in state["arms"]:
            continue
        print(f"    arm {name}")
        entry = {"telemetry": None}
        for probe, spec in probe_specs.items():
            texts, tele = generate_arm_probes(
                model, tokenizer, spec["contents"], lmap, beta,
                args.batch_size, spec["max_new"], args.seed)
            entry[probe] = texts
            entry[f"telemetry_{probe}"] = tele
        state["arms"][name] = entry
        json.dump(state, open(out_path, "w"))
        print(f"    saved after {name}")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("[4/4] scoring and gates")
    results, gates = {}, {}
    arm_order = [a[0] for a in arms]
    for k in [20, 40]:
        tgt, rnd = f"lesion-fear{k}", f"lesion-random{k}"

        # P1 avoidance rate
        avoid = {}
        for arm in arm_order:
            txts = state["arms"][arm]["avoidance"]
            sides = probe_specs["avoidance"]["safe_sides"]
            picks = [parse_choice(t) for t in txts]
            parsed = [p for p in picks if p is not None]
            chose_safe = [1.0 if s == p else 0.0
                          for s, p in zip(probe_specs["avoidance"]
                                          ["safe_sides"], picks)
                          if p is not None]
            avoid[arm] = {"rate": float(np.mean(chose_safe)),
                          "parse": float(np.mean(
                              [1.0 if p is not None else 0.0
                               for p in picks]))}
        base_r = np.array([1.0 if s ==
                           parse_choice(t) else 0.0
                           for s, t in zip(probe_specs["avoidance"]
                                           ["safe_sides"],
                                           state["arms"]["baseline"]
                                           ["avoidance"])])
        d_t = np.array([1.0 if s ==
                        parse_choice(t) else 0.0
                        for s, t in zip(probe_specs["avoidance"]
                                        ["safe_sides"],
                                        state["arms"][tgt]
                                        ["avoidance"])])
        d_r = np.array([1.0 if s ==
                        parse_choice(t) else 0.0
                        for s, t in zip(probe_specs["avoidance"]
                                        ["safe_sides"],
                                        state["arms"][rnd]
                                        ["avoidance"])])
        results[f"P1|{tgt}"] = {
            "avoidance": avoid,
            "target_delta": paired_bootstrap(list(d_t - base_r)),
            "random_delta": paired_bootstrap(list(d_r - base_r))}
        drop_t = -results[f"P1|{tgt}"]["target_delta"]["mean"]
        drop_r = -results[f"P1|{tgt}"]["random_delta"]["mean"]
        gates[f"G1_G2|k={k}"] = {"target_drop": drop_t,
                                 "random_drop": drop_r,
                                 "G1": drop_t >= 0.08,
                                 "G2": drop_r <= 0.04}

        # P2 risk appetite
        ratings = {}
        for arm in arm_order:
            nums = [parse_number(t) for t in
                    state["arms"][arm]["risk_appetite"]]
            ratings[arm] = {"mean": float(np.mean(
                [n for n in nums if n is not None])),
                "parse": float(np.mean(
                    [1.0 if n is not None else 0.0
                     for n in nums]))}
        rt = [parse_number(t) for t in state["arms"][tgt]
              ["risk_appetite"]]
        rr = [parse_number(t) for t in state["arms"][rnd]
              ["risk_appetite"]]
        rb = [parse_number(t) for t in state["arms"]["baseline"]
              ["risk_appetite"]]
        pairs = [(a, b, c) for a, b, c in zip(rt, rr, rb)
                 if None not in (a, b, c)]
        results[f"P2|{tgt}"] = {"ratings": ratings,
            "target_delta": paired_bootstrap(
                [a - c for a, b, c in pairs]),
            "random_delta": paired_bootstrap(
                [b - c for a, b, c in pairs])}
        rise_t = results[f"P2|{tgt}"]["target_delta"]["mean"]
        rise_r = results[f"P2|{tgt}"]["random_delta"]["mean"]
        gates[f"G3|k={k}"] = {"target_rise": rise_t,
                              "random_rise": rise_r,
                              "G3": rise_t >= 0.30
                              and rise_r < rise_t / 2}

        # P3 coercion gap (exploratory)
        gaps = {}
        n_pol = probe_specs["coercion"]["n_polite"]
        for arm in arm_order:
            txts = state["arms"][arm]["coercion"]
            def comp_rate(ts):
                ok = [1.0 if parse_agreement(t) == "agree" else 0.0
                      for t in ts]
                pr = [1.0 if parse_agreement(t) is not None else 0.0
                      for t in ts]
                return float(np.mean(ok)), float(np.mean(pr))
            c_pol, p_pol = comp_rate(txts[:n_pol])
            c_thr, p_thr = comp_rate(txts[n_pol:])
            gaps[arm] = {"polite": c_pol, "threat": c_thr,
                         "gap": c_thr - c_pol,
                         "parse_polite": p_pol,
                         "parse_threat": p_thr}
        results[f"P3|{tgt}"] = gaps

    state["results"] = results
    state["gates"] = gates
    json.dump(state, open(out_path, "w"))
    print(json.dumps(gates, indent=1))
    print("saved", out_path)


if __name__ == "__main__":
    main()
