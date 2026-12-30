const chat=document.getElementById("chat")
const form=document.getElementById("form")
const text=document.getElementById("text")
const button=form.querySelector("button")

//add one line to the chat 
function show(who, words){
    const line=document.createElement("p"); //new empty line
    line.className=who;//label
    line.textContent=words;//plain text only 
    chat.append(line);//put on page

    chat.scrollTop=chat.scrollHeight; //scroll down to newest message

    return line;

}

//runs every time send is hit
form.addEventListener("submit", async(event)=> {
    event.preventDefault();// no reloading page
    const question=text.value.trim();// read box and cut extra spaces
    if (!question) return;//empty, do nothing

    text.value="";
    button.disabled=true;
    show("you", question)
    const answer=show("agent", "...")//placeholder until answer comes

    try{
        //send message to server and wait for reply
        const reply=await fetch("/chat", {
            method:"POST", 
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({text:question})

        });
        if (reply.status==409) throw new Error("the agent is busy, try again in a moment. ");
        if (!reply.ok) throw new Error("status: "+reply.status);
        const data=await reply.json()
        answer.textContent=data.answer;

    } catch(error){
        answer.textContent="Something went wrong: "+ error.message;

    }
    button.disabled=false; //ready for next message
})

//ask server forr the chat and draw it
async function loadHistory(){
    const reply=await fetch("/history");
    const lines=await reply.json();
    chat.replaceChildren();

    for (const line of lines) show (line.who, line.text);
}
loadHistory();//runs once when page opens

//runs every time new chat is cliked
const newButton= document.getElementById("new")
newButton.addEventListener("click", async()=> {
    if(button.disabled) return;
    if (!confirm("Delete this chat?")) return;
    const reply= await fetch("/new", {method: "POST"});
    if (!reply.ok) return alert("The agent is busy");
    chat.replaceChildren();
});


text.addEventListener("keydown", (event)=>{
    if (event.key==="Enter" && !event.shiftKey){
        event.preventDefault();
        if (!button.disabled) form.requestSubmit();
    }

});