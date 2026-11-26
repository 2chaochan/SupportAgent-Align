"""Targeted editorial corrections found while reading the final 90-example preview."""
import json
from generate_deepseek_sop import ROOT, write_json

EDITS = {
    '买咖啡机送咖啡豆，豆子没收到': '先看看赠品是店铺承诺还是平台活动提供。如果是店铺承诺，保存商品页或聊天记录找卖家核对；如果是平台活动，按活动说明从官方渠道确认赠品安排。',
    '盒子封口贴是完好的，卖家说封口完好就不可能少': '封口完好也不能直接断定是您弄丢。把封口贴现状、箱内全部板件和包装清单拍清楚，在售后里说明缺少哪一板；协商仍未解决，再申请平台核查。',
    '之前维修换过一次主板，现在又坏了同一个问题': '可以把上次维修单和这次故障记录一起提交，说明同一问题再次出现，申请复查。能否继续免费维修，需要结合原保修服务、维修记录和本次检测情况确认。',
    '我下单好几天了，订单还是待发货，物流那栏空白': '待发货时可能还没有生成可查的运单。先对照订单的发货约定；如果已超过约定或需要了解进度，可以从这笔订单联系商家核实交运安排。',
    '我收到短信说快递异常，让我加微信处理': '先别加陌生微信，也不要按短信要求转账或提供验证码。仅凭这条短信还不能确认来源，您直接打开原订单核对物流，再通过官方渠道联系商家或承运方确认。',
    '快递员说系统里我的地址不详，件被放到附近代收点': '先联系派件员问清代收点名称和具体位置，方便的话请对方通过官方渠道补充说明。联系不上时，用单号找承运方客服核查去向，不用自己逐个代收点寻找。',
    '我选的是次日达，但下单后页面预计变成三天后': '先保存下单时的次日达承诺和现在的预计日期，从订单联系客服确认承诺是否适用于这笔订单，以及为什么发生变化。如果确实急用，也可以同时询问可用的处理方案。',
    '我点了订单里的修改配送时间，但现在预计送达还是原来的': '先看修改记录有没有明确的成功提示。只有提交记录、或者新旧时间仍不一致时，建议联系订单客服或配送方确认最终安排，别仅凭旧的预计日期判断。',
    '我买的是定制款，页面写7个工作日发货，今天第8个工作日': '先看约定是从付款、确认定制方案还是其他时间起算，以及有没有写清工作日的计算方式。按对应起点核对后，若确实超期仍未发货，就保存约定并联系商家说明。',
    '卖家页面写“48小时发货”，但我下单后他私聊说这款要等一周': '可以先保留原页面的48小时承诺和商家改口的聊天，明确表示您不同意延后，并询问处理方案。如果实际超过原约定仍未发货，再从订单渠道提交这些材料核实。',
    '我用礼品卡付的，取消后礼品卡的钱会退到卡里还是账户余额': '先看这笔取消订单的退款流水，确认具体返还渠道，再核对卡余额或账户明细。看不出对应关系时，带上支付记录从订单官方客服入口核查。',
    '我不太会操作，订单详情里哪个是修改订单按钮': '在对应订单的详情页找“修改订单”入口，能进入的话再看允许修改哪些内容。如果没找到，先确认打开的是这笔订单的详情页；仍没有入口时，联系订单客服确认当前是否支持修改。',
    '我已经申请过两次退款都被卖家拒绝了，现在页面只有撤销申请': '先保留两次申请及拒绝理由，不必为了找别的入口先撤销。可以从订单官方客服入口联系人工，说明售后页面只剩撤销按钮，请对方确认当前可用的申诉或介入方式。',
}

def main():
    path=ROOT/'synthetic_sft_review.jsonl'
    rows=[json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]
    changes=[]
    for row in rows:
        query=row['messages'][1]['content']
        for needle,answer in EDITS.items():
            if needle in query:
                changes.append({'source_id':row['metadata']['source_id'],'original_answer':row['messages'][2]['content'],'revised_answer':answer,
                                'reason':'Targeted correction of unsupported process, policy, or assumed facts found in preview.'})
                row['messages'][2]['content']=answer
                row['metadata']['editorial_spot_check']={'editor':'Codex','human_review':False,'revision':True}
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    write_json(ROOT/'editorial_spot_check_report.json',{'revised_records':len(changes),'changes':changes,'human_review':False,
                                                       'coverage':'Targeted preview reading; not exhaustive semantic validation.'})
    print('spot_edits',len(changes))

if __name__=='__main__':main()
