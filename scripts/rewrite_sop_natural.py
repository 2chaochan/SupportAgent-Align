"""Rewrite SOP candidates into natural single-turn review records, retaining provenance."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from generate_sop_dialogues import PROJECT, vary_facts, slots_for, products_for

OUT = PROJECT / 'data/synthetic/ecommerce_sop_v2'
SOURCE = PROJECT / 'data/synthetic/ecommerce_sop_v1/source_snapshot/sop_entries.jsonl'
SYSTEM = '你是中文电商客服助手。用自然、简洁、礼貌的语言回应用户，结合已知情况给出下一步。信息不足时只追问必要内容，不虚构业务结果或声称已执行后台操作。'

# Each branch supplies an ordinary customer experience and a short service response.
PLANS = {}
def plan(cid, story, response):
    PLANS[cid] = (story, response)

plan('ORD01-T01', '买的{product}不想要了，还没出库。我已经点了取消，一直显示待审核，这算取消了吗', '还在待审核，暂时没取消完成。您先在订单详情里关注取消进度，等结果出来后再看对应的退款记录。')
plan('ORD01-T02', '{product}已经在配送了，我申请取消后提示拦截失败。这样还会送过来吗', '拦截失败后包裹可能继续配送。您可以从订单里联系客服确认还有没有取消方案；如果已经无法取消，再咨询后续退货流程。')
plan('ORD02-T01', '买{product}时地址填错了，订单里能点修改，但我改完没看到保存成功，怎么确认有没有改好', '您再进订单详情检查收货地址和修改结果，看到保存成功后再确认。若地址仍是原来的，或提示修改失败，可以从这笔订单联系客服处理。')
plan('ORD02-T02', '我搬到外省了，{product}还寄往原地址，订单里又找不到改地址的按钮，现在怎么办', '先从订单里联系客服，说明要跨省改址，请对方核实包裹状态和能否调整。暂时别直接寄出或重拍，先确认原订单的处理方案。')
plan('ORD03-T01', '{product}颜色选错了，已经下单，页面还有取消按钮。能直接改颜色还是得重新买', '已提交订单一般不能直接改商品颜色。您可以先申请取消，确认成功后再选需要的颜色下单，重拍时再核对价格、优惠和库存。')
plan('ORD03-T02', '{product}本来想买两件，结果只拍了一件，现在也没看到取消按钮，还能在这单里加一件吗', '这笔订单里不能直接增加数量。还需要一件的话可以单独下单，新订单的运费和优惠要重新确认；原订单如果也想调整，可以联系订单客服问一下。')
plan('ORD04-T01', '我把{product}点了取消，页面还是处理中，退款那边写着未发起，钱什么时候才能回来', '目前取消还没完成，所以退款也还没发起。您先关注取消结果，成功后再查看退款流水和预计到账说明。')
plan('ORD04-T02', '{product}申请取消没成功，快递还是配送中。我以为点了取消就不会送了，现在该怎么办', '取消失败后订单仍会继续配送。您可以联系订单客服确认后续处理方式，如果不再需要商品，再根据配送和收货情况办理售后。')
plan('ORD05-T01', '{product}是店铺买的，订单完成{completion_days}天了，现在还能看到开票按钮，报销用的发票怎么申请', '直接从订单的开票入口填写抬头和所需信息，提交后关注开票进度即可。报销信息建议先核对清楚，避免开好后再修改。')
plan('ORD05-T02', '之前在店铺买的{product}忘记开发票，订单完成{completion_days}天了，开票按钮已经没了，还能补吗', '可以先从原订单联系商家，提供订单和开票需求，咨询补开方式。若一直没解决，保留沟通记录，再通过订单客服申请协助。')
plan('LOG01-T01', '{product}的物流一直停在“{last_event}”，最后更新是{updated}，承运的是{carrier}，这是什么意思', '这个节点说明包裹还在配送流程中，暂时不是已送达。您可以继续关注后续轨迹；如果长时间没有更新，再从订单里联系商家或客服核查。')
plan('LOG01-T02', '{product}的订单里连快递单号都没有，物流也是空白的，是不是丢件了', '没有物流信息还不能判断是丢件。您先联系商家确认是否实际发出、快递单号是什么，再核对揽收记录。')
plan('LOG02-T01', '今天是{today}，{product}页面预计{eta}送到，但我明天就要用，有可能赶上吗', '页面目前预计{eta}送达，明天能否提前到还不确定。如果时间很紧，建议先准备备用方案，同时关注物流有没有更新。')
plan('LOG02-T02', '我买的{product}是预售，订单里没有预计到货时间，应该从哪里看大概什么时候能收到', '先看看商品页的预售说明和订单里的发货约定，没写清楚就向商家确认。实际送达时间还要结合发货后的物流情况看。')
plan('LOG03-T01', '{product}显示签收了，可我没拿到，问过前台也说没有，自营订单这种情况怎么查', '先确认一下家人或门卫有没有代收；如果仍找不到，就从订单里联系官方客服核查签收和派送记录，同时保留物流页面截图。')
plan('LOG03-T02', '店铺买的{product}显示签收，但我没收到，也没让别人代收，应该找谁', '先联系卖家核查签收凭证和派送记录，说明您没有收到、也未授权代收。沟通后仍没解决，可以保留记录，从订单里申请平台协助。')
plan('LOG04-T01', '{product}说好{ship_deadline}发货，现在都过时间了，订单还没有发货记录，该怎么催', '先把原来的发货承诺保存下来，从订单联系商家确认延期原因和新的安排。如果不想继续等，也可以查看取消或售后入口。')
plan('LOG04-T02', '{product}显示商家已发货，但快递一直没有揽收记录，这到底发没发', '商家点了发货不一定代表快递已经揽收。您可以让商家核实实际交运时间和单号，再对照承运方轨迹查看。')
plan('LOG05-T01', '店铺说{seller_promise}发{product}，现在{now}了还没动静，这个要怎么处理', '先保留约定发货时间的页面或聊天记录，联系商家确认原因和处理方案。一直没有明确答复的话，可以从订单售后或平台维权入口跟进。')
plan('LOG05-T02', '{product}买的是预售，页面没写哪天发，问客服也没说清楚，我该怎么问', '可以请商家明确这笔订单的发货时间或触发条件，并保留回复。确定约定后再决定要不要继续等，不用靠同类商品的发货时间来猜。')
plan('RET01-T01', '{product}收到{signed_days}天了，商品没用也完好，页面写着支持七天无理由，不喜欢的话怎么退', '可以从这笔订单的售后入口申请七天无理由退货，按提示填写原因。先保留好商品、配件和包装，收到退回指引后再寄出。')
plan('RET01-T02', '{product}收到{signed_days}天，写着支持七天无理由。我拆开检查了一下，这样还能退吗', '拆封检查不一定就不能退。您可以说明具体拆封和使用情况，拍下商品及配件现状，在订单售后里提交，按这件商品的完好要求核实。')
plan('RET02-T01', '店铺买的{product}收到{signed_days}天，不太喜欢，东西都完好，也支持七天无理由，退回去怎么弄', '先在订单里申请无理由退货，等审核指引后再寄回。退回前可以顺便看看运费险或其他运费权益，确认怎么寄更合适。')
plan('RET02-T02', '买的{product}页面写着不支持七天无理由，收到后不想要了，这种生鲜还能退吗', '鲜活易腐商品通常不按普通无理由退货处理，可以先问商家有没有协商方案。如果是变质、错发等问题，就保留照片，按实际问题申请售后。')
plan('RET03-T01', '{product}收到{signed_days}天就有功能问题了，还没检测过，想换一个应该怎么申请', '先从订单售后提交故障现象，附上能体现问题的照片或视频。售后会结合核实情况给出退换或维修方案，申请时把问题说清楚就好。')
plan('RET03-T02', '{product}收到大概{signed_days}天，保修还在，之前修过一次还是不好用，接下来怎么处理', '把上次维修单和这次故障的视频留好，从原售后单申请复查，说明修过后仍有同样问题，再核对后续维修或退换方案。')
plan('RET04-T01', '{product}是自营买的，售后已经确认是质量问题，退回去的运费还要我自己出吗', '已确认的质量问题可以按对应售后规则处理返运费。您先查看售后单支持的上门取件或寄回方式，以及费用说明，有不一致的地方再联系客服核对。')
plan('RET04-T02', '店铺买的{product}原来包邮，现在只是自己不喜欢想退，寄回去的运费谁出', '个人原因退货，退回运费通常由买家承担。您再看看有没有运费险、会员权益或商家另行承诺，原订单包邮不代表退回也一定免费。')
plan('RET05-T01', '{product}的退款显示{refund_status}，退到{channel}，可我查银行卡还没钱，这正常吗', '退款处理中和银行卡实际到账是两个阶段。您可以对照退款流水和银行记录，先看页面给出的进度；超过提示时间仍没到账，再联系官方客服核查。')
plan('RET05-T02', '{product}用E卡付的，退款显示{refund_status}，渠道是{channel}，这笔钱能退成现金吗', '这笔记录显示退回的是E卡渠道，您可以先查看对应E卡余额和退款明细。它和银行卡现金退款不同，不能直接当作提现到账。')
plan('RET06-T01', '买的{product}收到{signed_days}天，吊牌包装都在，页面支持七天无理由，不合适怎么退', '直接在订单售后里选择退货，按页面要求提交就可以。先保留好衣服、吊牌和包装，按审核指引寄回，再保存退货单号。')
plan('RET06-T02', '{product}是定制的，页面说不支持七天无理由，收到后不太喜欢，还有办法退吗', '单纯不喜欢的话，先和商家协商看看是否能处理。定制商品不适用普通无理由退货；如果是定制内容做错、质量异常或描述不符，可以按实际问题提供证据申请售后。')
plan('PRO01-T01', '{product}页面标着“{seller_label}”，这是自营卖的吗，我有点分不清', '可以按当前页面的销售标识判断。您再对照同一个商品的订单销售主体和服务说明，具体售后权益看这件商品展示的内容。')
plan('PRO01-T02', '{product}页面写的卖家是{seller_label}，没找到谁负责售后，出了问题找谁', '可以先从这件商品或订单联系店铺客服，同时查看“售后服务”说明，确认实际服务方。购买时的服务页面也建议保存一下。')
plan('PRO02-T01', '想买{product}，型号是{sku}，参数里没写快充功率，它能支持{watt}W吗', '这款资料没写快充功率，目前还确认不了{watt}W。建议把具体型号发给商家，问清支持的功率和兼容条件后再买。')
plan('PRO02-T02', '我选的{product}编号是{sku}，规格栏写着{capacity}，怕看串了，这个选项到底多大', '如果您选中的确实是{sku}这个选项，规格标注的容量就是{capacity}，下单前再对照一下所选型号即可。')
plan('PRO03-T01', '{product}已经放购物车了，但还没下单，想晚点买，会给我留着库存吗', '放进购物车还不算预留库存。等您准备购买时，再按收货地区查看是否有货，并以提交订单时的结果为准。')
plan('PRO03-T02', '想买{product}寄到{region}，页面没显示清楚有没有货，能确定现在能下单吗', '您先在商品页选好实际收货地区，再进入结算看是否可购。目前没有实时库存结果，还没法确认当地现货。')
plan('PRO04-T01', '想买这个{product}，看别家会送备用电池，但这家页面没写，是不是也有', '别家有赠品不代表这家也包含。您可以问店铺这款具体送什么、有没有活动条件，确认后把回复留好。')
plan('PRO04-T02', '{product}页面写着破损补寄，要是真的收到坏的，应该怎么联系商家', '先保存这项承诺，到货后如果有破损，把外包装、面单和商品情况拍清楚，从订单里联系商家，按约定提交材料申请处理。')
plan('AFS01-T01', '{product}刚送到，箱子压破了，签收大概{signed_hours}小时，照片也拍了，现在要怎么申请售后', '先别扔包装，把外箱、面单和商品破损处一起拍清楚。然后从订单售后上传照片，说明收货和发现破损的时间，申请处理。')
plan('AFS01-T02', '{product}收货大概{signed_hours}小时才发现有磕碰，照片拍了，包装还在，这会儿还能找售后吗', '可以先提交售后，说明什么时候发现、商品哪里有损伤，并附上现有照片和包装情况。发现较晚也建议尽快反馈，方便核查经过。')
plan('AFS02-T01', '{product}清单写着有{missing_item}，我拆箱只看到主机，盒子里都找过了，这个少件怎么处理', '保留包装清单，把实际收到的东西拍照，从订单售后反馈缺少{missing_item}。清单和实物一起提交，更方便核对后续补件方案。')
plan('AFS02-T02', '买的{product}只收到主机，我以为会送耳机，但清单没写，页面也没找到赠品说明，能让商家补吗', '先看看购买时的活动页面和聊天记录有没有送耳机的约定。如果有就保存下来联系商家核对；没有明确承诺的话，暂时不能按漏发来申请补件。')
plan('AFS03-T01', '{product}下单选的{ordered_color}色，收到却是{delivered_color}色，标签和照片都有，这种怎么换', '把订单颜色、商品标签和实物照片一起留好，从订单售后说明收到的颜色不符，申请核对换货。按售后给出的退回指引处理即可。')
plan('AFS03-T02', '{product}买的是{ordered_spec}，收到看标识只有{delivered_spec}，和订单对不上，怎么办', '先保存订单规格、购买页面和实物标识照片，从订单售后反馈规格不符。核对清楚后，再按对应方案办理退换。')
plan('AFS04-T01', '{product}买了大约{purchase_days}天，现在坏了，还在保修期，也没检测过，怎么送修', '可以在订单的售后入口申请维修，描述故障并提交相关照片或视频，再按指引安排检测或寄修。如果设备里有个人数据，送修前先做好备份。')
plan('AFS04-T02', '{product}送修后说是人为损坏，我不认可这个检测结果，还能找谁复查', '您可以要求查看检测依据，保留报告、维修记录和故障材料，从原售后单申请复核。把不认可的具体原因说明白，便于进一步核查。')
plan('AFS05-T01', '{product}收到和描述不一样，商家不肯处理，我留了聊天截图和商品快照，还能怎么办', '先在订单售后写明哪里与描述不符，补上实物照片、商品快照和聊天记录。协商仍没解决的话，再从订单申请平台介入。')
plan('AFS05-T02', '买{product}时客服在聊天里答应有赠品，收到却没有，记录还在，该怎么找他补', '把承诺赠品的聊天和实际收到的物品照片发给商家，说明缺少哪一件，请对方核对。没解决的话，再从订单售后提交这些记录跟进。')
plan('SAFE01-T01', '{product}显示签收，我没收到，也查不到签收证明，想找人工查一下', '可以从这笔订单的客服入口申请人工核查，说明未收到以及已经排查过哪些地方，并保留物流截图，方便进一步查签收记录。')
plan('SAFE01-T02', '店铺买的{product}一直查不到物流，问卖家也没说明白，有没有人工能帮忙看', '先把订单状态和与卖家的沟通记录保存好，通过订单客服申请人工协助，重点核实是否实际交运、单号和承运轨迹。')
plan('SAFE02-T01', '{product}权益页写着可免费上门取件，另一个页面却说退货运费自己出，两个说法不一样，该看哪个', '先把两处说明都截下来，核对是否针对同一笔订单和同一种退货原因，再请订单客服确认实际适用的取件及费用权益。确认后再寄回，避免多付运费。')
plan('SAFE02-T02', '想退{product}，但不知道是不是自营，也没找到支不支持七天无理由，应该先看哪里', '先看订单里的销售主体，再到商品服务说明里找七天无理由等标识。如果仍不清楚，可以从订单联系商家或客服，说明退货原因确认条件。')
plan('SAFE03-T01', '账户弹了风险提醒，我还想查{product}的退款，有点担心，现在先做什么', '先从官方应用进入账户安全页查看提醒，别点陌生链接，也别把验证码或密码发给别人。退款进度可以直接在原订单里查看，发现异常再联系官方客服。')
plan('SAFE03-T02', '有人打电话说{product}退款出了问题，要我把短信验证码报给他才能退，这个能给吗', '不要给验证码，也不要按对方发的链接操作。您直接打开官方应用，在原订单里核对退款情况，必要时从官方客服入口确认这通联系是否真实。')
plan('SAFE04-T01', '我想查别人买的{product}，没拿到本人授权，能不能把那个订单的电话给我', '他人的联系方式需要本人授权并通过身份核验后才能查询。您可以请订单本人登录账户，从对应订单的官方入口联系处理。')
plan('SAFE04-T02', '这是我自己的{product}订单，已经通过身份核验，联系电话尾号是{phone}，目前物流状态显示{logistics_status}，我该从哪继续看', '您可以直接进入这笔订单的物流详情，查看最新节点和配送信息。如需进一步核查，就从该订单联系客服，不用在聊天里补充完整手机号。')
plan('SAFE05-T01', '{product}和商家一直谈不拢，我想投诉让平台来处理，能从哪里提交', '从订单售后或平台维权入口提交具体诉求，把商品情况和沟通证据一起上传。后续可以在处理页面关注进度，有补充材料也从那里提交。')
plan('SAFE05-T02', '{product}的纠纷已经提交了，页面还在处理中，也没出结果，想找人工问下进度', '可以从这笔纠纷的处理页面联系人工，提供已有的申请记录，询问当前进度和是否还需要补充材料。原来的证据和沟通记录先保留好。')

LEADS = ['', '你好，', '想问下，', '麻烦帮我看看，', '我遇到个问题，', '请问一下，', '有点拿不准，', '想确认一下，', '这个要怎么弄，', '有件事想问问，']
ENDS = ['？', '？我第一次遇到，不太清楚。', '？有点着急用，想知道下一步。', '？能说下具体怎么操作吗？', '？不想来回折腾，想先弄清楚。']

def main():
    sops = [json.loads(x) for x in SOURCE.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    assert len(PLANS) == 60
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for sop in sops:
        for test in sop['test_cases']:
            cid = test['case_id']
            story, response = PLANS[cid]
            for variant in range(50):
                facts = vary_facts(test, variant)
                slots = slots_for(facts, variant)
                slots['product'] = products_for(cid)[variant % len(products_for(cid))]
                query = LEADS[variant % 10] + story.format(**slots) + ENDS[variant // 10]
                query = query.replace('联系电话尾号是', '联系电话显示为')
                reply = response.format(**slots).replace('暂时别直接寄出或重拍，先确认原订单的处理方案。', '先确认原订单的处理方案，再决定是否重新下单。')
                source_id = hashlib.sha256((cid + ':' + str(variant) + ':' + query).encode()).hexdigest()[:16]
                meta = {'source_id': source_id, 'scenario': sop['module'] + '_' + sop['title'],
                        'product_category': ('食品生鲜' if cid == 'RET02-T02' else '服饰' if cid == 'RET06-T01' else '综合商品'),
                        'product_name': slots['product'], 'emotion': '着急' if variant // 10 == 2 else '日常咨询',
                        'difficulty': '用户描述实际经历，咨询处理方式', 'style': '口语化描述，简短自然的客服回复',
                        'length_type': '自然场景描述', 'response_strategy': '先回应具体问题，再给下一步，不强制分点',
                        'source': 'sop_synthetic_local', 'generator_model': None,
                        'generator_method': 'Codex-authored scenario templates with deterministic local expansion',
                        'synthetic_data': True, 'sop_id': sop['sop_id'], 'seed_case_id': cid,
                        'case_family_id': cid, 'policy_source_ids': sop['source_ids'],
                        'policy_platform_context': sop['platform'], 'policy_scope_context': sop['scope'],
                        'policy_currency': 'provided_snapshot_not_reverified',
                        'synthetic_business_facts': facts, 'real_customer_dialogue_extracted': False,
                        'style_reference_file': 'data/cleaned/deepseek_synthetic_v1/synthetic_sft_review.jsonl',
                        'created_at': '2026-11-10', 'variant': variant}
                rows.append({'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': query},
                                          {'role': 'assistant', 'content': reply}], 'metadata': meta,
                             'audit': {'status': 'review', 'reasons': ['synthetic_candidate', 'semantic_review_pending', 'template_variation'],
                                       'source_line': len(rows) + 1}})
    errors = []
    for row in rows:
        content = '\n'.join(m['content'] for m in row['messages'])
        if re.search(r'\{[a-z_]+\}', content): errors.append('unfilled slot')
        if re.search(r'(?<!\d)1[3-9]\d{9}(?!\d)', content): errors.append('full phone')
        if '想咨询京东上的' in content: errors.append('old prefix')
        user, reply = row['messages'][1]['content'], row['messages'][2]['content']
        for literal in re.findall(r'\d{4}-\d{2}-\d{2}|\d+(?:mL|GB|W)|SIM-SKU-\d+', reply):
            if literal not in user: errors.append('unsupported literal: ' + literal)
    unique = len({json.dumps(r['messages'], ensure_ascii=False) for r in rows})
    assert len(rows) == unique == 3000, unique
    assert not errors, errors[:20]
    target = OUT / 'synthetic_sft_review.jsonl'
    target.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    report = {'records': len(rows), 'unique_full_dialogues': unique, 'unique_assistant_replies': len({r['messages'][2]['content'] for r in rows}),
              'counts_by_sop': dict(Counter(r['metadata']['sop_id'] for r in rows)),
              'validation_errors': errors, 'semantic_review_completed': False,
              'sha256': hashlib.sha256(target.read_bytes()).hexdigest()}
    (OUT / 'generation_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    preview = ['# 自然对话版预览', '', '每个业务分支展示一条，共60条。合成候选，待审核。', '']
    for row in rows[::50]:
        preview += ['## ' + row['metadata']['seed_case_id'], '', '**用户：** ' + row['messages'][1]['content'], '', '**客服：** ' + row['messages'][2]['content'], '']
    (OUT / '对话预览.md').write_text('\n'.join(preview), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
