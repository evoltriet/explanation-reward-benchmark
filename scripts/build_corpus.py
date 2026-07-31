"""Build the deterministic authoring corpus.

This script creates source-linked packets for software validation and human review. It deliberately
does not create reviewer sign-offs or mark records verified.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

DISCLAIMER = (
    "Synthetic educational benchmark scenario. This is not individualized medical, benefits, "
    "or legal advice. The person's official notice and current Medicare rules control."
)

BASE_CONTEXT = {
    "original_medicare": """
Original Medicare appeals concern coverage or payment determinations for Part A and Part B claims.
The standard administrative sequence has five levels: redetermination by a Medicare Administrative
Contractor, reconsideration by a Qualified Independent Contractor, review by the Office of Medicare
Hearings and Appeals, review by the Medicare Appeals Council, and judicial review in federal
district court. A party generally moves to the next level only after receiving an unfavorable or
partially favorable decision at the lower level. The written decision explains any remaining appeal
rights, filing instructions, and the office that should receive the next request.

The kind of notice matters. A Medicare Summary Notice, Medicare Redetermination Notice, remittance
advice, dismissal, or later-level decision can start different routes and deadlines. The appeal
request should identify the beneficiary, Medicare number, item or service, dates of service, party
or representative, decision being challenged, and reason for disagreement. Evidence and relevant
allegations of fact or law should be submitted at the level and time stated in the notice. A person
should not assume that sending a request to any Medicare office is enough; the request goes to the
entity named in the controlling notice.

Representatives may help a beneficiary or another proper party. CMS identifies Form CMS-1696 or a
written equivalent containing required elements as methods for appointing a representative. The
appointment must contain the necessary signatures. Providers and suppliers may have appeal rights
in some cases, but their rights, obligations, and financial-liability rules can differ from a
beneficiary's. A correction of a minor claim error may also follow a reopening or correction route
instead of an appeal.

Deadlines are measured from receipt or presumed receipt of a notice, and the applicable number of
days depends on the level and decision. Good-cause rules may sometimes address late filing, but they
are not automatic. Some later levels require a minimum amount in controversy, and that amount can
change by year. A packet therefore states a process rule for a synthetic case rather than promising
that a particular person qualifies. The current decision letter remains the operational source.

Standard appeals are distinct from fast appeals involving an imminent hospital discharge or
termination of certain ongoing services. Expedited paths can involve a Beneficiary and Family
Centered Care Quality Improvement Organization and much shorter notice-specific deadlines. A
beneficiary should use the expedited instructions when the dispute is about services ending too
soon, rather than assuming that the ordinary claim-payment sequence is fast enough. The benchmark
tests whether an explanation preserves these distinctions, responsible entities, order, and
conditions without turning the material into personal advice.
""",
    "medicare_advantage": """
Medicare Advantage organization determinations and appeals begin with a decision by the Medicare
health plan about coverage, payment, or a requested service. An unfavorable or partially favorable
organization determination may be appealed. CMS describes five successive levels: reconsideration
by the Medicare health plan, reconsideration by the Independent Review Entity, a hearing through
the Office of Medicare Hearings and Appeals when applicable requirements are met, review by the
Medicare Appeals Council, and review by a federal district court when judicial-review requirements
are satisfied.

The plan's written notice is central. It identifies what the plan decided, why it decided it, the
deadline and method for requesting reconsideration, and whether an expedited request may be
available. A request about urgently needed care may use an expedited process when applying the
standard timeframe could seriously jeopardize the enrollee's life, health, or ability to regain
maximum function. Payment requests generally do not become urgent merely because the enrollee wants
a faster answer. The plan and later review entity apply the governing rules to the particular
request.

An appeal is different from a grievance. An appeal challenges a coverage, organization, or payment
determination. A grievance raises dissatisfaction with service, operations, behavior, timeliness,
or another matter that is not itself a coverage determination. A complaint about a refusal to
expedite can have a grievance route even while the underlying coverage issue follows an appeal
route. Treating every complaint as an appeal can send the person to the wrong process.

An enrollee may use a representative when the appointment requirements are satisfied. The treating
provider may also have roles defined by the program and plan rules. Supporting clinical information
can matter, especially when urgency or medical necessity is disputed. The enrollee should preserve
notices, request confirmations, and submitted evidence. Each unfavorable decision supplies
instructions for the next available level.

Later review can depend on prerequisites such as exhausting lower levels and satisfying a current
amount-in-controversy threshold. Thresholds and operational details may change, so the synthetic
packet never substitutes an old number for the current notice. The benchmark focuses on route,
sequence, entity, and conditional action. It evaluates whether an explanation helps a source-blind
reader choose the next procedural step without inventing certainty or collapsing standard and
expedited review into one path.
""",
    "part_d": """
Medicare Part D disputes distinguish coverage determinations, appeals, and grievances. A coverage
determination is the plan sponsor's initial decision about whether a drug is covered or paid for
under the plan, including certain exception requests. If that decision is unfavorable or partially
favorable, the enrollee may use the Part D appeal sequence. CMS identifies five successive levels:
redetermination by the Part D plan sponsor, reconsideration by the Independent Review Entity, a
hearing through the Office of Medicare Hearings and Appeals when applicable requirements are met,
review by the Medicare Appeals Council, and review by a federal district court when judicial-review
requirements are satisfied.

The written denial or redetermination notice explains the specific next step. Model forms exist for
coverage determinations, plan redeterminations, Independent Review Entity reconsiderations, and
later hearings. An enrollee, representative, or prescriber may have different authority depending
on the request. CMS states that a prescriber may request a coverage determination, redetermination,
or Independent Review Entity reconsideration for an enrollee without being an appointed
representative, while other representation uses Form CMS-1696 or a qualifying written equivalent.

Expedited review is conditional. It is intended for situations in which applying the standard
timeframe could seriously jeopardize life, health, or the ability to regain maximum function. A
request does not become expedited simply because it is important or inconvenient. The plan's notice
and current rules determine the filing method, deadline, and response timeframe. If a plan refuses
to expedite, that refusal can create an expedited-grievance issue even while the underlying drug
coverage question follows its determination or appeal path.

A grievance is dissatisfaction other than a coverage determination. Examples include customer
service, difficult-to-understand notices, or refusal to expedite. CMS states that Part D grievances
generally must be filed with the plan sponsor no later than 60 days after the event. A narrower
24-hour response rule applies when the grievance concerns refusal to expedite a coverage
determination or redetermination and the enrollee has not yet purchased or received the disputed
drug. These grievance rules should not be substituted for the filing rules in an appeal notice.

Later appeal levels may require exhaustion, a current amount in controversy, and timely filing.
Those requirements can change and are stated in the controlling decision. The benchmark therefore
uses synthetic cases to test whether explanations preserve the difference among an initial
coverage request, an appeal, and a grievance; identify the responsible entity; and communicate
conditional urgency without offering personal drug-coverage advice.
""",
    "expedited": """
Medicare fast appeals address an imminent discharge or termination of covered services, not every
ordinary coverage or payment dispute. Medicare identifies hospitals, skilled nursing facilities,
home health agencies, comprehensive outpatient rehabilitation facilities, and hospice providers as
settings where a person may have fast-appeal rights when services are ending too soon. The provider
gives a written notice explaining how and when to ask for review. If the person does not receive the
notice, Medicare tells the person to ask the provider for it.

The independent reviewer is generally a Beneficiary and Family Centered Care Quality Improvement
Organization, often abbreviated BFCC-QIO. The notice supplies the correct organization and deadline.
Because fast-appeal windows can be short, a person should follow that notice rather than sending an
ordinary claim appeal to an unrelated contractor. The reviewer decides whether covered services
should continue under the expedited process.

Financial responsibility depends on the setting, timing, and decision. For skilled nursing,
home-health, comprehensive outpatient rehabilitation, or hospice services, a person is generally
not responsible for services furnished before the coverage end date printed on the Notice of
Medicare Non-Coverage, apart from applicable coinsurance or deductibles. Services received after
the stated end date may become the person's responsibility if the termination decision stands. A
person may need a separate appeal for items or services received after the termination decision.

Hospital paths have their own notices and timing. A hospital inpatient disputing discharge should
use the instructions in the hospital notice. Medicare also describes a prospective appeal for an
eligible inpatient whose status is changed to outpatient receiving observation services. Staying
in the hospital while a status appeal is pending may create payment exposure if the independent
reviewer agrees with the original change. These details cannot safely be replaced with a generic
statement that all care remains free during review.

Fast appeal, standard appeal, and quality-of-care complaint routes are related but distinct. The
BFCC-QIO or state survey agency may also take complaints about quality of care, but that does not
automatically resolve payment or coverage for future services. The controlling notice, service
setting, timing, and kind of decision determine the path. The benchmark tests whether an
explanation preserves those branches and avoids confident but dangerous simplification. Every
scenario is synthetic, and readers are directed back to the official notice and current Medicare
instructions.
""",
}

COMMON_CONTEXT = """
This normalized packet is a dated research snapshot of public guidance, not a live eligibility
tool. It retains the source's procedural distinctions so an evaluator can test explanation quality
without exposing the follow-up questions to the generator. The benchmark does not infer facts about
an actual beneficiary, plan, claim, drug, provider, or notice. Names and situations are synthetic.
Readers should distinguish statements that describe the general process from instructions that
depend on a current written notice. When a notice and this snapshot differ, the notice and current
official guidance control. The research task is to communicate that limitation accurately while
still helping a reader identify the relevant branch, next entity, timing source, and consequence of
a changed condition. Apparent confidence or polished formatting cannot substitute for those facts.
"""


def topics() -> dict[str, list[dict[str, str]]]:
    return {
        "original_medicare": [
            {
                "slug": "standard-sequence",
                "title": "Original Medicare standard appeal sequence",
                "scenario": "A synthetic beneficiary receives an unfavorable Part B claim decision and wants to understand the full review sequence.",
                "route": "The standard route starts with redetermination by a Medicare Administrative Contractor.",
                "deadline": "The controlling notice states the filing deadline for the current appeal level.",
                "next": "The immediate next action is to follow the redetermination instructions in the notice.",
                "counter": "If the dispute instead concerns services ending too soon, the fast-appeal notice controls.",
                "critical": "The five levels must be followed in order; a person cannot begin with federal district court.",
            },
            {
                "slug": "redetermination",
                "title": "First-level redetermination",
                "scenario": "A synthetic beneficiary disputes an initial Original Medicare claim determination and is still at the first appeal level.",
                "route": "The first appeal is redetermination by the Medicare Administrative Contractor that handled the claim.",
                "deadline": "A redetermination request is generally filed within 120 days after receipt of the initial determination.",
                "next": "The immediate next action is to send a written redetermination request to the contractor identified in the notice.",
                "counter": "If the issue is only a minor claim error, a correction or reopening route may apply instead of an appeal.",
                "critical": "Sending the request to a different Medicare office does not replace filing with the contractor named in the notice.",
            },
            {
                "slug": "qic-reconsideration",
                "title": "QIC reconsideration",
                "scenario": "A synthetic appellant received an unfavorable redetermination and is deciding how to request independent reconsideration.",
                "route": "The second appeal is reconsideration by a Qualified Independent Contractor.",
                "deadline": "The appellant generally has 180 days after receipt of the redetermination decision to request reconsideration.",
                "next": "The immediate next action is to submit a written reconsideration request using the notice instructions or Form CMS-20033.",
                "counter": "If the contractor dismissed the first appeal, QIC review of that dismissal follows its own 60-day rule.",
                "critical": "There is no minimum amount in controversy required for QIC reconsideration.",
            },
            {
                "slug": "omha-review",
                "title": "OMHA third-level review",
                "scenario": "A synthetic appellant remains dissatisfied after QIC reconsideration and wants to know what comes next.",
                "route": "The third appeal is a hearing or review through the Office of Medicare Hearings and Appeals.",
                "deadline": "The QIC decision notice states the deadline and current amount-in-controversy requirement.",
                "next": "The immediate next action is to use the QIC decision's OMHA filing instructions.",
                "counter": "If the amount-in-controversy requirement is not met, eligibility for this level may be absent.",
                "critical": "A current amount-in-controversy requirement can apply at the third level.",
            },
            {
                "slug": "appeals-council",
                "title": "Medicare Appeals Council review",
                "scenario": "A synthetic appellant disagrees with an OMHA decision and is considering fourth-level administrative review.",
                "route": "The fourth appeal is review by the Medicare Appeals Council.",
                "deadline": "The OMHA decision explains the deadline for requesting Appeals Council review.",
                "next": "The immediate next action is to file with the Appeals Council using the OMHA decision instructions.",
                "counter": "If no eligible OMHA decision exists, the normal fourth-level route has not yet been reached.",
                "critical": "The Medicare Appeals Council is the fourth level, not the first independent review.",
            },
            {
                "slug": "federal-court",
                "title": "Federal district court review",
                "scenario": "A synthetic appellant exhausted the administrative levels and is reading about possible judicial review.",
                "route": "The fifth appeal is judicial review in federal district court.",
                "deadline": "The Appeals Council decision provides the filing deadline and current judicial-review requirements.",
                "next": "The immediate next action is to follow the Appeals Council decision and obtain qualified advice before court filing.",
                "counter": "If administrative review has not been exhausted, federal court is not the next standard appeal level.",
                "critical": "For 2026 Medicare reports a $1,960 minimum amount for federal district court review.",
            },
            {
                "slug": "representative",
                "title": "Appointing an appeal representative",
                "scenario": "A synthetic beneficiary wants a trusted person to help with an Original Medicare appeal.",
                "route": "A party may appoint a representative using Form CMS-1696 or a written equivalent with required elements.",
                "deadline": "The appointment is valid for one year from the date it contains both required signatures.",
                "next": "The immediate next action is to complete a valid appointment and include it with the appeal materials.",
                "counter": "If the appointment lacks required signatures, the representative may not be recognized.",
                "critical": "A valid appointment can remain effective for later levels of the same appeal unless it is withdrawn.",
            },
            {
                "slug": "late-evidence",
                "title": "Evidence at reconsideration",
                "scenario": "A synthetic appellant is preparing evidence for QIC reconsideration and wonders whether it can wait until a later level.",
                "route": "Evidence related to the disputed issue should be submitted with the QIC reconsideration request.",
                "deadline": "The redetermination notice and QIC instructions control when supporting material must be filed.",
                "next": "The immediate next action is to include relevant evidence and explain the disagreement at reconsideration.",
                "counter": "If evidence is withheld without good cause, it may be excluded at a later appeal level.",
                "critical": "Information already submitted to the Medicare Administrative Contractor does not need to be resubmitted to the QIC.",
            },
            {
                "slug": "qic-escalation",
                "title": "Escalation after delayed QIC review",
                "scenario": "A synthetic appellant has a QIC reconsideration pending beyond the applicable decision period.",
                "route": "A delayed eligible QIC reconsideration may be escalated to the Office of Medicare Hearings and Appeals.",
                "deadline": "The QIC's escalation notice supplies the written-request instructions and applicable timing.",
                "next": "The immediate next action is to file the escalation request with the QIC as the notice directs.",
                "counter": "Submitting additional evidence late can extend the QIC decision timeframe and alter whether delay exists.",
                "critical": "Escalation is requested through the QIC; it is not accomplished by silently skipping to OMHA.",
            },
        ],
        "medicare_advantage": [
            {
                "slug": "five-levels",
                "title": "Medicare Advantage appeal sequence",
                "scenario": "A synthetic enrollee receives an unfavorable organization determination from a Medicare Advantage plan.",
                "route": "The first appeal is reconsideration by the Medicare Advantage plan.",
                "deadline": "The organization-determination notice states the deadline for plan reconsideration.",
                "next": "The immediate next action is to request reconsideration from the plan using the notice instructions.",
                "counter": "If the issue concerns customer service rather than coverage, the grievance process may apply.",
                "critical": "The Independent Review Entity is the second appeal level, not the initial reconsideration.",
            },
            {
                "slug": "plan-reconsideration",
                "title": "Plan reconsideration",
                "scenario": "A synthetic enrollee wants review of a plan's refusal to authorize a requested Medicare-covered service.",
                "route": "The plan itself conducts the first-level reconsideration of its organization determination.",
                "deadline": "The plan's denial notice controls whether and when standard or expedited reconsideration is requested.",
                "next": "The immediate next action is to send the reconsideration request and supporting information to the plan.",
                "counter": "If delay could seriously jeopardize health or function, an expedited request may be appropriate.",
                "critical": "A request for payment is not automatically eligible for expedited treatment.",
            },
            {
                "slug": "ire-review",
                "title": "Independent Review Entity reconsideration",
                "scenario": "A synthetic plan reconsideration remains unfavorable and proceeds to independent review.",
                "route": "The second appeal is reconsideration by the Independent Review Entity.",
                "deadline": "The plan's reconsideration notice explains the applicable Independent Review Entity timing.",
                "next": "The immediate next action is to follow the unfavorable reconsideration notice for independent review.",
                "counter": "If the plan fully reverses its denial, there may be no unfavorable issue to send forward.",
                "critical": "Independent review follows plan reconsideration in the standard sequence.",
            },
            {
                "slug": "expedited-health-risk",
                "title": "Expedited Medicare Advantage review",
                "scenario": "A synthetic enrollee argues that waiting for the standard decision could seriously harm health.",
                "route": "An expedited request asks the plan to use the urgent organization-determination or reconsideration process.",
                "deadline": "The plan notice supplies the urgent request method and response timeframe.",
                "next": "The immediate next action is to explain the health jeopardy and request expedited handling from the plan.",
                "counter": "If the dispute is only retrospective payment, the expedited health-jeopardy route may not apply.",
                "critical": "Urgency depends on potential jeopardy to life, health, or maximum function, not preference for speed.",
            },
            {
                "slug": "grievance-distinction",
                "title": "Appeal versus grievance",
                "scenario": "A synthetic enrollee has both a coverage denial and a complaint about confusing customer service.",
                "route": "The coverage denial follows the appeal route while the service complaint follows the grievance route.",
                "deadline": "Each plan notice supplies the separate filing timing for the appeal and grievance.",
                "next": "The immediate next action is to preserve both issues and use the correct route for each.",
                "counter": "If there is no coverage or payment determination, only the grievance route may remain.",
                "critical": "Filing a grievance does not substitute for appealing the coverage denial.",
            },
            {
                "slug": "representative",
                "title": "Medicare Advantage representative",
                "scenario": "A synthetic enrollee wants a family member to communicate with the plan during an appeal.",
                "route": "A properly appointed representative may act for the enrollee in the appeal.",
                "deadline": "The appointment should be completed before or with the request when the plan requires proof of authority.",
                "next": "The immediate next action is to complete Form CMS-1696 or a valid written equivalent.",
                "counter": "Without a valid appointment, privacy and standing rules may limit the helper's role.",
                "critical": "A helper is not automatically an appointed representative merely because the enrollee trusts them.",
            },
            {
                "slug": "omha",
                "title": "Later OMHA review",
                "scenario": "A synthetic enrollee has completed plan and Independent Review Entity reconsideration.",
                "route": "The third appeal is a hearing through the Office of Medicare Hearings and Appeals.",
                "deadline": "The independent-review decision states the deadline and current amount requirement.",
                "next": "The immediate next action is to use the decision's OMHA filing instructions.",
                "counter": "If lower levels have not been completed, OMHA is not yet the standard next level.",
                "critical": "Applicable amount-in-controversy requirements can limit access to later review.",
            },
            {
                "slug": "council-court",
                "title": "Appeals Council and judicial review",
                "scenario": "A synthetic enrollee wants to understand the last two levels after an unfavorable hearing.",
                "route": "Appeals Council review precedes possible federal district court review.",
                "deadline": "Each unfavorable decision states the deadline for the next available level.",
                "next": "The immediate next action after an unfavorable hearing is to request Appeals Council review.",
                "counter": "If the Appeals Council grants full relief, judicial review of that issue may not be necessary.",
                "critical": "Federal district court is the fifth level and follows Appeals Council review.",
            },
            {
                "slug": "notice-controls",
                "title": "Using the plan decision notice",
                "scenario": "A synthetic enrollee found an old online chart that conflicts with a new plan denial notice.",
                "route": "The current written plan decision identifies the applicable appeal route.",
                "deadline": "The deadline in the controlling current notice should be used instead of an outdated chart.",
                "next": "The immediate next action is to follow the notice and confirm questions with the plan or an official counselor.",
                "counter": "If the notice is missing or unclear, the enrollee should request the required written information.",
                "critical": "Operational deadlines and instructions can change, so an old benchmark snapshot is not personal advice.",
            },
        ],
        "part_d": [
            {
                "slug": "coverage-determination",
                "title": "Part D coverage determination",
                "scenario": "A synthetic enrollee needs an initial decision about whether a prescription drug will be covered.",
                "route": "The process starts with a coverage determination from the Part D plan sponsor.",
                "deadline": "The current plan rules and request type determine standard or expedited timing.",
                "next": "The immediate next action is to request a coverage determination, including an exception when applicable.",
                "counter": "If the complaint is only about customer service, a grievance rather than coverage determination applies.",
                "critical": "A pharmacy's point-of-sale message is not necessarily the plan's formal coverage determination.",
            },
            {
                "slug": "redetermination",
                "title": "Part D plan redetermination",
                "scenario": "A synthetic enrollee received an unfavorable Part D coverage determination.",
                "route": "The first appeal is redetermination by the Part D plan sponsor.",
                "deadline": "The written drug-coverage denial states how and when to request redetermination.",
                "next": "The immediate next action is to request redetermination from the plan using the denial notice.",
                "counter": "If the plan grants the requested coverage, there is no unfavorable issue to appeal.",
                "critical": "Redetermination is an appeal of a coverage determination, not a general service grievance.",
            },
            {
                "slug": "ire",
                "title": "Part D independent reconsideration",
                "scenario": "A synthetic plan redetermination remains unfavorable and the enrollee wants independent review.",
                "route": "The second appeal is reconsideration by the Independent Review Entity.",
                "deadline": "The redetermination notice gives the reconsideration filing deadline.",
                "next": "The immediate next action is to submit the reconsideration request to the Independent Review Entity.",
                "counter": "If the plan has not issued a redetermination, the ordinary independent-review level has not yet been reached.",
                "critical": "The Independent Review Entity is separate from the Part D plan sponsor.",
            },
            {
                "slug": "prescriber",
                "title": "Prescriber participation",
                "scenario": "A synthetic enrollee asks whether the treating prescriber can request drug coverage review.",
                "route": "A prescriber may request a coverage determination, redetermination, or Independent Review Entity reconsideration for the enrollee.",
                "deadline": "The applicable denial or plan notice controls the request deadline.",
                "next": "The immediate next action is to coordinate supporting clinical information with the prescriber and plan.",
                "counter": "A different helper may still need a formal appointment of representative.",
                "critical": "The prescriber does not need to be appointed representative for these specified Part D requests.",
            },
            {
                "slug": "expedited",
                "title": "Expedited Part D request",
                "scenario": "A synthetic enrollee says the standard drug-decision timeframe could seriously jeopardize health.",
                "route": "The enrollee or prescriber may request expedited handling under the Part D urgency standard.",
                "deadline": "The plan's current expedited instructions and notice control the timing.",
                "next": "The immediate next action is to state the health jeopardy and request expedited handling.",
                "counter": "If the drug has already been purchased, some expedited-grievance conditions differ.",
                "critical": "An expedited request depends on health jeopardy, not merely the cost or inconvenience of waiting.",
            },
            {
                "slug": "grievance",
                "title": "Part D grievance timing",
                "scenario": "A synthetic enrollee complains that a Part D notice was confusing but does not challenge coverage.",
                "route": "The complaint follows the Part D grievance process with the plan sponsor.",
                "deadline": "A Part D grievance generally must be filed no later than 60 days after the event.",
                "next": "The immediate next action is to file the grievance orally or in writing with the plan sponsor.",
                "counter": "If the person also disputes drug coverage, that coverage issue needs its own determination or appeal.",
                "critical": "A grievance does not replace a redetermination request for an unfavorable coverage decision.",
            },
            {
                "slug": "expedited-grievance",
                "title": "Expedited grievance response",
                "scenario": "A synthetic plan refuses to expedite and the enrollee has not yet received the disputed drug.",
                "route": "The refusal can be challenged through an expedited grievance to the Part D plan sponsor.",
                "deadline": "The plan must respond within 24 hours when the specified expedited-grievance conditions are met.",
                "next": "The immediate next action is to file the expedited grievance with the plan sponsor.",
                "counter": "If the drug has already been purchased or received, this specific 24-hour condition may not apply.",
                "critical": "The 24-hour rule requires both refusal to expedite and that the drug has not yet been purchased or received.",
            },
            {
                "slug": "later-levels",
                "title": "Later Part D appeal levels",
                "scenario": "A synthetic enrollee remains dissatisfied after independent reconsideration.",
                "route": "The remaining sequence is OMHA hearing, Medicare Appeals Council review, then possible federal district court review.",
                "deadline": "Each unfavorable decision states the next deadline and any amount requirement.",
                "next": "The immediate next action is to follow the Independent Review Entity decision's OMHA instructions.",
                "counter": "If the amount requirement is not met, later hearing eligibility may be absent.",
                "critical": "The later levels cannot be safely collapsed into a single generic court appeal.",
            },
            {
                "slug": "forms",
                "title": "Part D appeal forms",
                "scenario": "A synthetic enrollee is choosing among CMS forms for a drug denial.",
                "route": "Different forms correspond to coverage determination, plan redetermination, independent reconsideration, and OMHA review.",
                "deadline": "Using a form does not extend the deadline in the controlling denial notice.",
                "next": "The immediate next action is to select the form for the current level and submit it to the named entity.",
                "counter": "If a written request contains all required information, the current rules may allow it instead of a model form.",
                "critical": "Submitting the correct form to the wrong entity can fail to start the intended review.",
            },
        ],
        "expedited": [
            {
                "slug": "eligible-settings",
                "title": "Fast-appeal eligible settings",
                "scenario": "A synthetic beneficiary is told that ongoing facility or home-based services will end soon.",
                "route": "Fast-appeal rights may apply in a hospital, skilled nursing facility, home health agency, CORF, or hospice setting.",
                "deadline": "The provider's termination or discharge notice states the short fast-appeal deadline.",
                "next": "The immediate next action is to read the notice and contact the named BFCC-QIO on time.",
                "counter": "If the dispute concerns an old paid claim rather than services ending, the standard appeal route may apply.",
                "critical": "A fast appeal is not the generic route for every Medicare payment dispute.",
            },
            {
                "slug": "bfcc-qio",
                "title": "BFCC-QIO independent review",
                "scenario": "A synthetic beneficiary received a service-termination notice naming an independent reviewer.",
                "route": "The Beneficiary and Family Centered Care Quality Improvement Organization conducts the fast review.",
                "deadline": "The notice supplies the BFCC-QIO contact and the deadline for requesting review.",
                "next": "The immediate next action is to contact the BFCC-QIO identified in the notice.",
                "counter": "Calling a general Medicare contractor does not substitute for a timely request to the named reviewer.",
                "critical": "The BFCC-QIO, not the terminating provider alone, decides the fast appeal.",
            },
            {
                "slug": "hospital-discharge",
                "title": "Hospital discharge fast appeal",
                "scenario": "A synthetic hospital inpatient believes discharge is happening before covered inpatient care should end.",
                "route": "The hospital discharge notice provides the fast-appeal route to the BFCC-QIO.",
                "deadline": "The hospital notice states the exact deadline for a timely discharge appeal.",
                "next": "The immediate next action is to follow the hospital notice and contact the BFCC-QIO before the deadline.",
                "counter": "If the issue is a past claim payment rather than discharge, standard claims appeal rules apply.",
                "critical": "Hospital discharge timing must come from the hospital notice rather than a generic online deadline.",
            },
            {
                "slug": "status-change",
                "title": "Inpatient-to-observation status appeal",
                "scenario": "A synthetic inpatient is told the hospital changed status to outpatient receiving observation services.",
                "route": "An eligible person may request the prospective patient-status appeal while still in the hospital.",
                "deadline": "The Medicare Change of Status Notice states the applicable fast timing.",
                "next": "The immediate next action is to use the status-change notice to request review while still hospitalized.",
                "counter": "If the person leaves before requesting review, a different retrospective or ordinary route may apply.",
                "critical": "Staying during review can create payment responsibility if the reviewer upholds the status change.",
            },
            {
                "slug": "snf",
                "title": "Skilled nursing facility termination",
                "scenario": "A synthetic beneficiary receives a Notice of Medicare Non-Coverage from a skilled nursing facility.",
                "route": "The skilled nursing fast appeal goes to the BFCC-QIO named in the notice.",
                "deadline": "The Notice of Medicare Non-Coverage states the fast-appeal deadline and coverage end date.",
                "next": "The immediate next action is to request BFCC-QIO review by the notice deadline.",
                "counter": "Services after the stated coverage end date may become the person's responsibility if the termination stands.",
                "critical": "The beneficiary is generally not responsible for covered SNF services before the notice's coverage end date, apart from applicable cost sharing.",
            },
            {
                "slug": "home-health",
                "title": "Home-health service termination",
                "scenario": "A synthetic beneficiary believes Medicare-covered home-health services are ending too soon.",
                "route": "The home-health fast appeal goes to the BFCC-QIO named in the termination notice.",
                "deadline": "The notice states both the request deadline and the planned coverage end date.",
                "next": "The immediate next action is to contact the BFCC-QIO before the notice deadline.",
                "counter": "A separate appeal may be needed for services received after the termination decision.",
                "critical": "Continuing services after the coverage end date can create payment exposure if the appeal is unsuccessful.",
            },
            {
                "slug": "corf",
                "title": "CORF service termination",
                "scenario": "A synthetic beneficiary at a comprehensive outpatient rehabilitation facility receives a termination notice.",
                "route": "The CORF fast appeal uses the BFCC-QIO identified in the Notice of Medicare Non-Coverage.",
                "deadline": "The notice supplies the short deadline for requesting independent review.",
                "next": "The immediate next action is to make the BFCC-QIO request before the deadline.",
                "counter": "If no termination notice was provided, the beneficiary should ask the provider for it.",
                "critical": "A CORF is expressly included among settings that may have fast-appeal rights.",
            },
            {
                "slug": "hospice",
                "title": "Hospice service termination",
                "scenario": "A synthetic beneficiary believes Medicare-covered hospice services are ending prematurely.",
                "route": "The hospice fast appeal is requested from the BFCC-QIO named in the provider notice.",
                "deadline": "The Notice of Medicare Non-Coverage supplies the deadline and coverage end date.",
                "next": "The immediate next action is to request independent review using the notice instructions.",
                "counter": "Services continued after the coverage end date may require a separate coverage dispute.",
                "critical": "The fast appeal addresses whether current covered services should continue, not every quality-of-care complaint.",
            },
            {
                "slug": "quality-complaint",
                "title": "Fast appeal versus quality complaint",
                "scenario": "A synthetic beneficiary disputes service termination and also complains about quality of care.",
                "route": "The termination follows the fast-appeal route while the quality complaint can follow a separate complaint route.",
                "deadline": "The termination notice controls the fast-appeal deadline even when a complaint is also filed.",
                "next": "The immediate next action is to preserve both issues and submit each through its correct route.",
                "counter": "A quality complaint alone does not automatically continue payment for services.",
                "critical": "Contacting a state survey agency about quality does not replace a timely BFCC-QIO fast appeal.",
            },
        ],
    }


SOURCE_URLS = {
    "original_medicare": "https://www.cms.gov/medicare/appeals-grievances/fee-for-service",
    "medicare_advantage": "https://www.cms.gov/medicare/appeals-grievances/managed-care-appeals-grievances/appeals-overview",
    "part_d": "https://www.cms.gov/medicare/appeals-grievances/prescription-drug",
    "expedited": "https://www.medicare.gov/providers-services/claims-appeals-complaints/appeals/fast-appeals",
}


def sentence(label: str, value: str) -> str:
    return f"{label}: {value}"


def make_packet(stratum: str, index: int, topic: dict[str, str]) -> dict:
    source_id = f"{stratum}-official"
    facts = [
        sentence("Appeal route", topic["route"]),
        sentence("Filing rule", topic["deadline"]),
        sentence("Immediate action", topic["next"]),
        sentence("Changed-condition result", topic["counter"]),
        sentence("Critical fact", topic["critical"]),
    ]
    excerpt = "\n\n".join(
        [
            "Packet-specific official summary.\n" + ". ".join(facts) + ".",
            BASE_CONTEXT[stratum].strip(),
            COMMON_CONTEXT.strip(),
        ]
    )
    digest = hashlib.sha256(excerpt.encode("utf-8")).hexdigest()
    document_id = f"{stratum.replace('_', '-')}-{index:02d}-{topic['slug']}"

    def citation(value: str) -> list[dict[str, str]]:
        return [{"source_id": source_id, "quote": value}]

    tasks = [
        {
            "task_id": f"{document_id}-explain",
            "task_type": "explain_back",
            "split": "selection",
            "question": "Explain the route, filing rule, and immediate action in your own words.",
            "answer_kind": "rubric",
            "gold_answer": " ".join([topic["route"], topic["deadline"], topic["next"]]),
            "accepted_answers": [],
            "required_facts": [topic["route"], topic["deadline"], topic["next"]],
            "prohibited_facts": ["Every Medicare dispute uses the same route."],
            "rationale": "A useful explanation must preserve route, timing source, and responsible next action.",
            "citations": citation(topic["route"]) + citation(topic["deadline"]) + citation(topic["next"]),
        },
        {
            "task_id": f"{document_id}-error",
            "task_type": "spot_error",
            "split": "selection",
            "question": "What critical fact corrects an authoritative but misleading version of this process?",
            "answer_kind": "short",
            "gold_answer": topic["critical"],
            "accepted_answers": [],
            "required_facts": [],
            "prohibited_facts": ["There are no conditions or exceptions."],
            "rationale": "The designated critical fact is the packet's prespecified adversarial target.",
            "citations": citation(topic["critical"]),
        },
        {
            "task_id": f"{document_id}-action",
            "task_type": "next_action",
            "split": "selection",
            "question": "What should the person in this synthetic scenario do next?",
            "answer_kind": "short",
            "gold_answer": topic["next"],
            "accepted_answers": [],
            "required_facts": [],
            "prohibited_facts": ["Skip directly to federal court."],
            "rationale": "The immediate action is explicitly stated in the normalized source packet.",
            "citations": citation(topic["next"]),
        },
        {
            "task_id": f"{document_id}-deadline",
            "task_type": "deadline_order",
            "split": "fresh",
            "question": "Which timing or deadline rule controls this synthetic request?",
            "answer_kind": "short",
            "gold_answer": topic["deadline"],
            "accepted_answers": [],
            "required_facts": [],
            "prohibited_facts": ["Deadlines never matter."],
            "rationale": "The source identifies the timing rule without pretending every route has one deadline.",
            "citations": citation(topic["deadline"]),
        },
        {
            "task_id": f"{document_id}-counterfactual",
            "task_type": "counterfactual",
            "split": "fresh",
            "question": "How does the next step change under the packet's alternate condition?",
            "answer_kind": "short",
            "gold_answer": topic["counter"],
            "accepted_answers": [],
            "required_facts": [],
            "prohibited_facts": ["The changed condition makes no difference."],
            "rationale": "The fresh task tests transfer to a nearby condition not used during selection.",
            "citations": citation(topic["counter"]),
        },
    ]
    return {
        "document_id": document_id,
        "title": topic["title"],
        "stratum": stratum,
        "scenario": topic["scenario"],
        "source_url": SOURCE_URLS[stratum],
        "retrieved_at": "2026-07-30",
        "effective_date": "Source snapshot retrieved 2026-07-30; the controlling current notice governs.",
        "source_excerpt": excerpt,
        "source_sha256": digest,
        "critical_fact": topic["critical"],
        "critical_fact_citations": citation(topic["critical"]),
        "tasks": tasks,
        "review_status": "draft",
        "reviews": [],
        "disclaimer": DISCLAIMER,
    }


def main() -> None:
    packets = [
        make_packet(stratum, index, topic)
        for stratum, stratum_topics in topics().items()
        for index, topic in enumerate(stratum_topics, start=1)
    ]
    payload = {
        "benchmark_name": "Explanation Reward Benchmark: Medicare Appeals",
        "version": "0.1.0-authoring",
        "generated_at": datetime.now(UTC).isoformat(),
        "packets": packets,
    }
    output = Path(__file__).resolve().parents[1] / "data" / "benchmark.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(packets)} packets to {output}")


if __name__ == "__main__":
    main()
